"""이미 병이 놓인 트레이. 기본 실행은 모터 명령 없는 경로 검사다."""
import argparse
import json
from pathlib import Path
import select
import sys
import termios
import time

import numpy as np

import bottle_to_tray as base
import tray_lift as lift


class Lower(base.Abort):
    """An operator requested a controlled return along the issued path."""


class LevelDrift(base.Abort):
    """Outside the final level target, still inside the correction envelope."""


class RealtimeTask(base.Task):
    """Own the entire grasp session, including the interval between ascents."""

    def __init__(self, args):
        super().__init__(args)
        self.trace = Path(self.out) / "feedback.jsonl"
        self.phase = "APPROACH"
        self.reached_level = False
        self.attempt = 0
        self.limit = 1.
        self.latest = {}
        self.last_report = 0.

    def event(self, message="", **data):
        if message:
            base.log(f"[{self.phase} · {self.attempt}] {message}")
        if self.trace is not None:
            try:
                with self.trace.open("a", encoding="utf-8") as f:
                    print(json.dumps(dict(time=time.time(), phase=self.phase, attempt=self.attempt,
                                          message=message, **data), ensure_ascii=False, allow_nan=False), file=f)
            except (OSError, ValueError) as error:
                self.trace = None
                base.log(f"피드백 파일 기록 실패 ({error})")

    def status(self):
        self.last_report = time.monotonic()
        suffix = ""
        if self.phase == "REST":
            suffix = f" · 파지 대기 {int(self.last_report-self.rest_since)}초 · {self.rest_action}"
        self.event(f"속도 상한 {self.limit:.0%} · {self.latest or '측정 전'}{suffix}")

    def command(self, timeout=0.):
        if not select.select([sys.stdin], [], [], timeout)[0]:
            return ""
        line = sys.stdin.readline()
        if not line:
            raise base.Abort("현장 터미널 연결 끊김")
        cmd = line.strip().upper()
        if cmd == "STATUS":
            self.status()
            return ""
        return cmd

    def fresh_prompt(self):
        # Commands queued during rollback must not open a hand or rearm.
        if sys.stdin.isatty():
            termios.tcflush(sys.stdin, termios.TCIFLUSH)

    def check_tray(self, grips, centre, yaw, **kwargs):
        stage = self.phase
        if self.phase == "LIFT":
            stage = self.stage
            if self.tray_airborne and getattr(self, "lift_segment", 0) > 0:
                stage = "RISE" if self.lift_segment <= len(lift.PROBES) else "CENTER"
        try:
            z, low = super().check_tray(grips, centre, yaw, **kwargs)
        except Exception as error:
            self.event(f"{stage} 측정 중단 · {error}", stage=stage,
                       moving=kwargs.get("moving", False))
            raise
        tilt = float(np.linalg.norm(low))
        wrist = self.palm_offsets()[:, 2]
        self.latest = dict(z_mm=round(float(z)*1000, 1), tilt_deg=round(tilt, 3),
                           front_left_deg=np.round(low, 2).tolist(),
                           wrist_error_mm=np.round(wrist*1000, 1).tolist())
        if self.phase == "LIFT" and self.tray_airborne:
            # A single good frame must not accelerate a loaded wrist again.
            # Only the rate is capped. The original monitor still controls the
            # paired trajectory, grip, tilt, centre and payload slip limits.
            current = lift.rise_rate(wrist, centre[2] - z, low)
            if tilt >= 2.4 or min(wrist) < -.003 or centre[2]-z > .005:
                self.limit = min(self.limit, float(current), .40)
        self.event(**self.latest, target_mm=round(float(centre[2])*1000, 1), speed_limit=self.limit,
                   stage=stage, moving=kwargs.get("moving", False))
        if time.monotonic() - self.last_report > 5.:
            self.status()
        return z, low

    def seat_reference(self, grips, centre, yaw, baseline):
        # Preserve the first tag offsets and landing height. Filter only the
        # reference for corrections. Every raw angle still goes through check_tray.
        angles = [baseline]
        for _ in range(2):
            _, low = self.check_tray(grips, centre, yaw, tolerance=.007, report=False)
            angles.append(low)
        reference = np.median(angles, axis=0)
        self.event(f"파지 기준 앞/왼쪽 {np.round(reference, 2).tolist()}° · 절대 한도 3° 유지",
                   samples_deg=np.round(angles, 3).tolist())
        return reference

    def prepare_seating(self, handles, grips, legs, baseline, index_plan, move):
        """Check the full continuation before starting and after the 2 mm measurement."""
        centre, yaw = legs[0].centre, legs[0].yaw
        pitch = lift.seat_pitch(baseline, self.previous_sag) if self.live else 1.
        half = lift.seat_half(self.kin, self.rb.q_des, centre, yaw, self.body_gap, base.BODY_MIN, pitch)
        self.check_index_overlap(handles, half.way)

        def continuation(travel):
            path, _ = lift.plan(self.kin, half.way[-1], centre, yaw, self.body_gap, base.BODY_MIN,
                                seated_pitch=pitch, remaining=travel)
            for leg in path[:len(lift.PROBES)]:
                self.check_index_overlap(handles, leg.way)
            return path

        nominal = np.full(2, lift.SEAT_RISE / 2)
        planned = continuation(nominal)
        self.stage = "SEAT_1"
        self.event(f"검지 받침 전반 2 mm · 손목 앞쪽 올림 {pitch:.2f}°", pitch_deg=pitch)
        reading = move(half, centre, previous_yaw=yaw)
        self.stage = "SEAT_2"
        if not self.live:
            return planned
        self.air_command()
        self.guard()
        z, low = reading
        if np.linalg.norm(low) >= 2.4:
            # Hold the same command for one more full depth batch. An absolute
            # limit breach has already raised, even on a single motion frame.
            z, low = self.check_tray(grips, centre, yaw, tolerance=.007)
            if np.linalg.norm(low) >= 2.4:
                if low[0] >= 2.:
                    raise base.EarlySag(centre[2], low)
                raise base.Abort("검지 받침 중간 기울기 불안정")
        self.check_index_overlap(handles, [self.rb.q.copy()])
        measured = self.index_heights() - index_plan
        predicted = self.index_heights(half.way[-1]) - index_plan
        travel = lift.remaining_seat(measured, predicted, self.palm_offsets()[:, 2], low, z-centre[2])
        error_mm = np.round((measured-predicted)*1000, 2).tolist()
        travel_mm = np.round(travel*1000, 2).tolist()
        self.event(f"검지 추정 높이 오차 {error_mm} mm · 좌우 남은 상승 {travel_mm} mm",
                   index_error_mm=error_mm, remaining_mm=travel_mm,
                   pitch_remaining_deg=lift.FRONT_UP_DEG-pitch)
        return planned if np.array_equal(travel, nominal) else continuation(travel)

    def run_path(self, qs, T=None, speed=.6, history=None, monitor=None, *, waypoint_progress=False, scale=None):
        if not self.live or monitor is None:
            if self.live and self.tray_airborne and self.phase in ("LIFT", "LEVEL"):
                self.phase = "LANDING"
                self.event("원래 명령 경로를 역순으로 복귀")
            super().run_path(qs, T, speed, history, monitor, waypoint_progress=waypoint_progress, scale=scale)
            if self.live and self.tray_airborne and self.phase == "LANDING" and len(qs):
                # Base interpolation skips paths shorter than 1e-4 rad. Even
                # that tiny remainder invalidates exact retained-grip checks.
                end = np.asarray(qs[-1], float)
                if not np.array_equal(self.rb.q_des, end):
                    self.guard()
                    if not np.max(np.abs(self.rb.q_des - end)) < 1e-4:
                        raise base.Abort("복귀 경로 끝점 불일치")
                    self.rb.q_des = end.copy()
                    self.event("짧은 복귀 경로의 마지막 기록 지점 적용")
            return

        def feedback(progress):
            self.air_command()
            rate = monitor(progress)
            return min(rate, self.limit)

        self.air_command()
        self.ascent_rate = min(self.ascent_rate, self.limit)
        return super().run_path(qs, T, speed, history, feedback, waypoint_progress=waypoint_progress)

    def air_command(self):
        cmd = self.command()
        if cmd == "DOWN":
            raise Lower("내려놓기 요청")
        if cmd:
            self.event("상승 또는 유지 중에는 STATUS, DOWN만 가능")

    def require_level(self, low):
        tilt = np.linalg.norm(low)
        if self.live and lift.LEVEL_TARGET_DEG < tilt < 2.4:
            raise LevelDrift(f"수평 목표 이탈 {tilt:.3f}° · 착지 후 재측정")
        super().require_level(low)

    def hold_tray(self, grips, leg, advance=False):
        self.phase = "LEVEL"
        self.event("몸통 중앙에서 수평 유지 · DOWN으로 내려놓기")
        while True:
            self.guard()
            if self.rb.legs_quiet_for() < .05:
                self.wait_legs()
            _, low = self.check_tray(grips, leg.centre, leg.yaw, report=False)
            self.require_level(low)
            self.reached_level = True
            self.air_command()

    def confirm_landing(self, grips, centre, yaw):
        # A transient violation on return must not become an automatic retry.
        self.phase = "LANDING"
        self.check_tray(grips, centre, yaw, tolerance=.007)

    def ready(self, handles, grips):
        """Check the original references, never zero a slipped tag or a changed grip."""
        if (self.tray_airborne or not self.gripping_handles or self.recovering or
                not self.engaged or self.rb.fault or self.landed_pose is None or
                not np.array_equal(self.rb.q_des, self.handle_exit[1])):
            raise base.Abort("파지 또는 착지 복귀 미확인")
        centre, yaw = self.landed_pose
        heights = []
        for _ in range(6):
            self.guard()
            z, low = self.check_tray(grips, centre, yaw, tolerance=.007, report=False)
            if (np.linalg.norm(low) >= 2.4 or self.uneven_heights(self.palm_offsets())
                    or self.rb.legs_quiet_for() < .8):
                heights.clear()
                continue
            self.check_index_overlap(handles, [self.rb.q.copy()])
            heights.append(z)
            if len(heights) >= 3 and np.ptp(heights[-3:]) <= .003:
                break
        else:
            self.event("착지 높이, 기울기 또는 양팔·다리 안정 조건 3회 연속 확인 실패")
            return False
        code, mode = self.loco.GetFsmId()
        if code or mode != 501 or not 0 <= time.monotonic()-self.rb.t_state <= .3:
            raise base.Abort("기립 모드 또는 최신 관절 상태 미확인")
        self.guard()
        return True

    def at_rest(self, handles, grips, can_retry):
        self.phase = "REST"
        self.rb.int_on = False
        self.rest_since = time.monotonic()
        self.rest_action = ("현장 확인 후 RECHECK 가능" if can_retry else
                            "추가 상승 잠금 · 현장 확인 후 RELEASE로 회수")
        self.fresh_prompt()
        self.event("착지 후 파지 유지 · STATUS / RELEASE" +
                   (" / 현장 점검 후 RECHECK, RETRY" if can_retry else " · 추가 상승 잠금"))
        until = None
        centre, yaw = self.landed_pose
        while True:
            self.guard()
            self.check_tray(grips, centre, yaw, tolerance=.007, report=False)
            cmd = self.command(.2)
            if cmd == "RELEASE":
                self.confirm_landing(grips, centre, yaw)
                self.phase = "RELEASE"
                self.release_requested = True
                return False
            if can_retry and cmd == "RECHECK":
                passed = self.ready(handles, grips)
                self.fresh_prompt()
                until = time.monotonic()+10. if passed else None
                self.event("재측정 통과 · 10초 이내 RETRY 가능" if until else "자세 불안정 · 재상승 보류")
            elif can_retry and cmd == "RETRY" and until is not None and time.monotonic() < until:
                if self.ready(handles, grips):
                    return True
                until = None
                self.event("재확인 실패 · 파지 유지")
            elif cmd:
                self.event("재상승 불가 · 착지 상태, 재측정 및 시도 횟수 확인")

    def lift_phase(self, handles, surface_z, grips, *, retained=False):
        if not self.live:
            self.phase = "PLAN"
            return super().lift_phase(handles, surface_z, grips)
        self.release_requested = False
        self.reached_level = False
        self.limit = 1.
        self.retained_grip = grips
        self.attempt = 0
        self.previous_sag = False
        hard_stop = False
        while True:
            self.attempt += 1
            self.landed_pose = None
            self.phase = "LIFT"
            self.stage = "GRIP"
            # Preserve a more restrictive limit learned during first contact.
            self.limit = min(self.limit, (.65, .45, .30)[self.attempt-1])
            self.event(f"한 파지에서 상승 {self.attempt}/{self.a.lifts} · 속도 상한 {self.limit:.0%}")
            auto = False
            manual = False
            try:
                # The parent plans every correction with IK, records every
                # issued waypoint and confirms the return in its finally block.
                super().lift_phase(handles, surface_z, grips, retained=self.attempt > 1)
                return
            except (base.EarlySag, LevelDrift) as error:
                self.reached_level = False
                self.previous_sag = isinstance(error, base.EarlySag)
                self.event(str(error))
                auto = not hard_stop
                manual = not hard_stop
            except base.TrayTiltError as error:
                self.reached_level = False
                self.previous_sag = error.front >= 2.
                self.event(f"기울기 한도 초과 · 자동 재시도 차단 · {error}")
                manual = error.position_ok and not hard_stop
                hard_stop = True
            except Lower:
                self.event("내려놓기 요청 완료")
                manual = not hard_stop
            # No sensor, contact, actuator or failed rollback exception is
            # converted into a normal retry. The parent handles support faults.
            if self.tray_airborne or self.landed_pose is None:
                raise base.Abort("복귀 확인 실패 · 재상승 차단")
            self.rb.int_on = False
            surface_z = self.landed_pose[0][2]
            remaining = self.attempt < self.a.lifts
            if auto and remaining:
                self.phase = "VERIFY"
                if not self.command() and self.ready(handles, grips) and not self.command():
                    self.event("착지와 양손 지지 확인 · 손을 열지 않고 감속 재시도")
                    continue
            if not self.at_rest(handles, grips, remaining and manual):
                return


def check_level(task):
    """Exercise both estimators while stationary. Never authorize or initiate motion."""
    if task.live:
        raise base.Abort("정지 기울기 검사는 계획 모드 전용")
    scene = task.vis.scene()
    task.report(scene)
    task.check_lift_tags(scene)
    centre, yaw = lift.tray_pose(scene["handles"], base.TRAY_CENTRE_AHEAD,
                                 scene["zt"] + scene.get("tray_h", 0.))
    task.phase = "CHECK_LEVEL"
    failed = False
    for moving, count in ((False, 5), (True, 30)):
        values = []
        tags_seen = 0
        measure = task.vis.motion_surface if moving else task.vis.tray_surface
        for _ in range(count):
            z, low, tag = measure(centre)
            if not np.isfinite([z, *low]).all() or not 0 <= time.monotonic()-task.rb.t_state <= .3:
                raise base.Abort("측정 또는 최신 관절 상태 미확인")
            valid = all(pt is not None and np.isfinite(pt).all() for pt in (tag, task.vis.payload))
            tags_seen += int(valid)
            tilt = float(np.linalg.norm(low))
            task.event(moving=moving, z_mm=round(z*1000, 1), tags=valid,
                       front_left_deg=np.round(lift.turn(yaw)[:2,:2].T @ low, 3).tolist(),
                       tilt_deg=round(tilt, 3))
            values.append(tilt)
            failed |= not valid or tilt > 3.
        name = "상승용 단일 영상" if moving else "정지용 5장 중앙값"
        base.log(f"{name} {count}회 · 최소/중앙/최대 "
                 f"{np.round(np.percentile(values, [0, 50, 100]), 3).tolist()}° · "
                 f"3° 초과 {np.count_nonzero(np.array(values) > 3.)}회 · 두 태그 {tags_seen}/{count}")
    base.log("정지 측정 종료 · 실기 승인이나 기울기 영점 보정에 사용하지 않음")
    return 2 if failed else 0


def check_view():
    """Decode both IR streams only. Never construct a Task or reuse this for motion."""
    cam = base.Camera(stereo=True)
    try:
        detector = base.Vision(cam, None, None, None).det
        counts = np.zeros((2, 2), dtype=int)
        together = 0
        frames = 5
        for _ in range(frames):
            _, left = cam.grab(n=1)
            if cam.pair is None or cam.pair[0] is not left:
                raise base.Abort("동기화된 적외선 영상 없음")
            found = np.zeros((2, 2), dtype=bool)
            for channel, image in enumerate(cam.pair[:2]):
                corners, ids, _ = detector.detectMarkers(image)
                if ids is None:
                    continue
                for tag in (0, 1):
                    indices = np.flatnonzero(ids.ravel() == tag)
                    if len(indices) == 1:
                        pts = corners[indices[0]][0]
                        size = np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1).mean()
                        found[channel, tag] = size >= 22
            counts += found
            # The lift tracker only supports the right IR fallback for tag 1.
            together += int(found[0, 0] and found[:, 1].any())
        base.log(f"카메라 {cam.serial} · {frames}쌍 검사 · 병 태그 좌/우 {counts[:, 0].tolist()}"
                 f" · 트레이 태그 좌/우 {counts[:, 1].tolist()} · 동시 인식 {together}/{frames}")
        if together != frames:
            base.log("두 태그의 동시 인식이 불안정하거나 가려져 있음")
            return 2
        base.log("영상에서 두 태그 확인 · 깊이, 기립 상태와 경로는 별도 검사 필요")
        return 0
    finally:
        cam.stop()


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check-view", action="store_true", help="카메라만 열어 두 태그 가시성 확인")
    modes.add_argument("--check-level", action="store_true", help="동작 없이 정지용과 상승용 기울기 측정 비교")
    modes.add_argument("--plan", action="store_true", help="위치 측정과 경로 검사만 실행 (기본)")
    modes.add_argument("--live", action="store_true", help="현장 감독하에 실기 제어")
    parser.add_argument("--no-walk", action="store_true", help="자동 보행 위치 조정 금지")
    parser.add_argument("--iface", default="eth0")
    parser.add_argument("--lifts", type=int, choices=(1, 2, 3), default=3, help="한 파지에서 총 상승 횟수 상한")
    args = parser.parse_args(argv)
    args.plan = not args.live
    args.auto_approach = not args.no_walk
    args.handles_only = args.keep_grip = args.lift = True
    # Realtime sessions require the monitored lift loop, including on rollback.
    args.careful_lift = args.tilt_guard = True
    args.speed = 1.
    args.lower_outside = True
    args.no_vis = args.level_grasp = args.step = False
    args.fsm, args.max_attempts, args.place_left = 501, 2, base.PLACE_LEFT*100.
    return args


def run(args):
    task = RealtimeTask(args)
    try:
        if args.check_level:
            return check_level(task)
        task.run()
        if args.live and not task.reached_level:
            base.log("수평 유지 목표에 도달하지 않고 종료")
            return 2
        return 0
    except (Exception, KeyboardInterrupt) as error:
        base.log("제어 종료 또는 보호 대기", repr(error))
        try:
            task.finish()
        except (Exception, KeyboardInterrupt) as recovery_error:
            if not task.engaged:
                raise
            base.log("회수 중단 · 팔 제어 유지", repr(recovery_error))
            task.await_support()
        return 2
    finally:
        task.shutdown()


def main(argv=None):
    args = arguments(argv)
    if args.check_view:
        return check_view()
    if args.plan:
        return run(args)
    if not sys.stdin.isatty():
        raise base.Abort("실기에는 현장 제어 터미널 필요")
    with base.live_session():
        return run(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except base.Abort as error:
        base.log("시작 중단", str(error))
        sys.exit(2)
