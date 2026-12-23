"""Offline contract metadata for the loose pedestal scenario. No actuation."""
from copy import deepcopy
from dataclasses import replace

from robobridge_x.harness.recovery_program import MAX_ACTIONS
from robobridge_x.harness.selection import Evaluation
from robobridge_x.policies.notes import digest

PLACE_MM, CARRY_MM = 20, 15
FRESH_MS, CENTER_ERROR_MM = 250, 5
TILT_DEG, STOP_MM = 10, 20
FINGER_WARN_DEG, VIEW_WARN_MM, WINDOW_MS = .5, 8, 100
SCENE = dict(pedestal_mm=dict(width=150, depth=180, height=100, fixed=False),
             bottle_mm=dict(diameter=80, height=150), bottle_g=20, tray_g=640, handles=False)
SOURCES = {
    "prior": "사용자가 설명한 이전 실기 경험. 새 받침대 구성에서 재현 여부 미확인",
    "waist": "사용자가 제공한 손잡이 구성의 기립 전환 로그. 허리 지지 명령 비교",
    "field": "../field/README.md",
    "contact": "../field/contact-summary.md",
    "pilot": "../field/chain.py",
    "slip": "../field/slip.py",
    "replay": "REPLAY.md",
    "stress": "ROBUSTNESS.md",
    "design": "README.md",
    "place": "../../../cap_pnp/language_carry.py",
    "program": "../../../../RoboBRIDGE-X/src/robobridge_x/harness/recovery_program.py",
}


def center(mm):
    return dict(signal="center_error", axis="spatial", max=mm, unit="mm")


def risk(axis, symptom, response):
    return dict(axis=axis, symptom=symptom, response=response)


def note(source, text):
    return dict(source=source, text=text)


def profile(change, recheck, checks, cadence, limits, failures, notes, refs):
    return dict(change=change, recheck=recheck, checks=checks, cadence=cadence,
                limits=limits, failures=failures, notes=notes, refs=refs)


# Keep experience exclusively in Notes. The public contract contains the observable
# failure and review procedure, never run labels, case identifiers or success rates.
PROFILES = {
    "observe": profile(
        "새 프레임과 대상별 검출 상태를 얻는다. 미검출도 관측 결과다.",
        "촬영 시각이 갱신되거나 관측이 만료될 때", ("sensor_online",),
        "프레임 수신 시", dict(max_age_ms=FRESH_MS, replay_camera_hz=10,
                             observation_limits={"camera": "가려진 물체 위치는 미확인으로 둔다."}),
        [risk("temporal", "늦게 도착한 영상 또는 반복 프레임", "촬영 시각을 비교하고 이전 위치를 폐기한다."),
         risk("spatial", "목표가 시야 밖에 있음", "경로와 위치 근거 없이 탐색 보행으로 넘어가지 않는다.")],
        [note("prior", "이전에는 캔이 카메라에 보이지 않는 경우가 있었다.")],
        ["replay"]),
    "align_empty": profile(
        "빈손 상태에서 목표까지의 자세 오차를 줄이고 접근 경로를 다시 확인한다.",
        "정렬 구간 종료, 목표 소실 또는 경로 변경 시", ("hands_free", "target_localized"),
        "정렬 구간마다", dict(loaded_motion=False, clearance="무릎·책상·받침대 포함"),
        [risk("spatial", "무릎이나 팔의 경로 여유가 불명확함", "재관측하고 다음 구간을 보류한다."),
         risk("temporal", "이동 후 목표 오차가 줄지 않음", "이전 명령을 반복하지 않고 자세를 재측정한다.")],
        [note("field", "빈손으로 탐색하는 중에도 무릎이 책상에 닿아 중단된 경우가 있었다.")],
        ["field", "design"]),
    "pick_bottle": profile(
        "손이 병을 지지하며 병이 손과 함께 움직인다.",
        "접근 중 병 위치 변화 또는 닫은 뒤 파지 확인 시", ("bottle_follows_hand",),
        "접근·파지 확인 시", dict(walk=False, bottle_diameter_mm=SCENE["bottle_mm"]["diameter"],
                             observation_limits={"hand": "닫기 명령만으로 파지를 확인할 수 없다."}),
        [risk("spatial", "손을 닫기 전 병이 밀림", "접근을 보류하고 엄지와 병의 상대 위치를 다시 본다."),
         risk("temporal", "손만 이동하거나 지지 근거가 없음", "배치를 보류하고 파지 상태와 병 위치를 확인한다.")],
        [note("prior", "약간 굽힌 엄지가 접근 중 걸렸다는 보고가 있다. 병 크기와 손 자세가 달라 원인은 미확인이다.")],
        ["pilot", "design"]),
    "place_bottle": profile(
        "병을 트레이 중앙에 세워 놓고 손을 뺀다. 다음 동작의 중심 허용 오차까지 목표로 한다.",
        "손을 뺀 뒤 병과 트레이를 함께 재관측했을 때", ("hands_free", "bottle_upright", "bottle_on_tray", center(PLACE_MM)),
        "배치·해제 후", dict(walk=False, placement_max_mm=PLACE_MM, receiver_max_mm=CARRY_MM,
                           observation_limits={"camera": "서로 다른 프레임의 병과 트레이 위치를 합치지 않는다."}),
        [risk("spatial", "배치는 완료됐지만 운반 중심 조건이 불충분함", "재관측 후 거치와 재배치 가능 여부를 확인한다."),
         risk("temporal", "손을 뺀 뒤 트레이 위치가 확인되지 않음", "배치 완료를 보류한다. 병을 든 채 보행하지 않는다.")],
        [note("field", "중앙에 놓인 병이 태그를 가린 사례가 있어 검출 실패만으로 병이 떨어졌다고 판단하기 어렵다.")],
        ["place", "slip", "pilot"]),
    "recenter": profile(
        "거치 중인 트레이의 병을 운반 허용 범위 안에 다시 세운다.",
        "재배치 후 손을 빼고 중심 오차를 재측정했을 때", ("hands_free", "bottle_upright", "bottle_on_tray", center(CARRY_MM)),
        "미구현", dict(implemented=False, center_max_mm=CARRY_MM, walk=False),
        [risk("spatial", "거치 또는 재파지 경로 미확인", "교정을 보류하고 새 관측을 요청한다.")],
        [note("design", "높이가 달라 책상에서 사용한 파지 경로의 재사용 가능성은 검증되지 않았다.")],
        ["design"]),
    "seat_hands": profile(
        "받침대가 무게를 지지하는 동안 양손이 트레이 아래 진입 위치에 도달한다.",
        "손이 테두리를 지나거나 받침대 위치가 변할 때", ("bilateral_entry_observed", "tray_stable"),
        "진입 경로와 도착 시", dict(center_max_mm=CARRY_MM, fixed_pedestal=False, walk=False,
                               observation_limits={"hand": "진입 위치는 손의 하중 지지를 증명하지 않는다."}),
        [risk("spatial", "받침대 이동, 테두리 간섭 또는 좌우 진입 불균형", "들기를 보류하고 거치와 양손 경로를 재검사한다.")],
        [note("contact", "기준 자세에서 엄지와 검지는 옆 경사면, 나머지 세 손가락은 바닥에 닿았다. 먼 모서리 걸림은 확인되지 않았다.")],
        ["field", "design"]),
    "take_load": profile(
        "양손으로 하중을 받아 받침대에서 분리하고 팔 지지를 유지하며 인계 자세를 안정시킨다.",
        "분리 직후와 전환 직전, 지지 또는 명령 여유가 변할 때",
        ("both_supported", "pedestal_clear", "arm_support_live", "relative_motion_ok", "stable_window",
         "history_ready", "transfer_margin_ok", "state_fresh"),
        "시뮬레이션 물리 스텝마다", dict(sim_step_ms=2, walk=False, lift_check_ms=3000, min_lift_mm=20,
                                    center_max_mm=CARRY_MM, tilt_max_deg=TILT_DEG,
                                    observation_limits={"load": "접촉과 지지력, 기립 명령과 정책 첫 출력을 각각 비교한다."}),
        [risk("spatial", "편측 지지 소실 또는 받침대 재접촉", "인계를 보류하고 현재 지지와 거치 상태를 확인한다."),
         risk("temporal", "허리·발목 명령 여유나 첫 출력 연속성 미확인", "팔 지지를 유지하며 보행 전환을 보류한다.")],
        [note("waist", "이전 손잡이 구성에서는 허리 pitch 지지 명령을 정책 범위에서 재현하지 못했다. 해당 수치는 모터 한계로 쓸 수 없다."),
         note("prior", "전환 중 발목 하중 쏠림이 보고됐으나 원인은 미확인이다.")],
        ["slip", "design"]),
    "steadytray": profile(
        "양팔 지지를 유지하며 지정된 경로의 남은 거리를 줄이고 목적지에서 안정적으로 정지한다.",
        "구간 종료, 지지·방향·상대 이동 변화 또는 정지 관측창 종료 시",
        ("route_progress_verified", "stop_window_complete",
         dict(signal="stop_xy_span", axis="spatial", max=STOP_MM, unit="mm")),
        "정책 50 Hz, 시뮬레이션 물리 스텝 2 ms",
        dict(sim_step_ms=2, transfer_ms=1000, center_max_mm=CARRY_MM, tilt_max_deg=TILT_DEG,
             drift_from_separation_max_mm=30, sim_contact_loss_timeout_ms=50, stand_recontact=False,
             stop_window_ms=500, stop_xy_span_max_mm=STOP_MM,
             advisory=dict(finger_deg=FINGER_WARN_DEG, window_ms=WINDOW_MS, camera_motion_mm=VIEW_WARN_MM),
             observation_limits={"load": "손가락 경고만으로 미끄러짐을 확정할 수 없다.",
                                 "motion": "명령과 별도로 각 구간의 실제 변위를 관측한다."}),
        [risk("spatial", "한쪽 지지 소실 또는 상대 이동 초과", "새 이동을 보류하고 지지와 정지 조건을 재검사한다."),
         risk("temporal", "실측 방향이 목표와 다르거나 정지 후에도 움직임이 남음", "완료를 보류하고 구간 변위와 횡이탈, 정지 편차를 분리해 본다.")],
        [note("prior", "양쪽 손잡이와 병이 있던 무거운 구성에서 보행 시작 후 균형을 잃었다. 후진 입력 뒤 일시적인 전방 쏠림인지 지속 전진인지는 불명확하다."),
         note("field", "양손 접촉이 있어도 외력으로 트레이가 미끄러질 수 있고 후진 중 옆으로 벗어날 수 있다."),
         note("replay", "손가락이 벌어지는 변화는 상대 이동 중단보다 먼저 나타난 경우와 중단 없이 나타난 경우가 모두 있다."),
         note("stress", "손 지지 조건이 달라지면 같은 방향 보정에서 정지 실패가 늘었다. 후진 초기 전진량과 명령 지연, 이동 중 횡이탈을 함께 확인할 필요가 있다.")],
        ["slip", "replay"]),
    "direct": profile(
        "빈손 재관측·정렬로 요청한 관측 또는 자세의 변화를 확인한다.",
        "매 호출 전후 및 호출 예산 소진 시", ("subcall_verified",),
        "하위 호출마다", dict(max_actions=MAX_ACTIONS, recheck_each_call=True, loaded_motion=False),
        [risk("temporal", "하위 동작의 진입 조건 만료 또는 반복 호출", "호출을 보류하고 같은 후보 목록에서 다시 검사한다.")],
        [note("design", "지지를 유지한 채 복구하는 동작은 이 조합으로 검증되지 않았다.")],
        ["program", "design"]),
}

LABELS = {"stress": "시뮬레이션 교란 비교", "prior": "이전 실기 보고", "waist": "이전 손잡이 실기 로그", "field": "받침대 시뮬레이션",
          "contact": "시뮬레이션 접촉 분석", "replay": "기존 기록 재검토", "design": "미검증 설계"}


def enrich(contract, with_notes):
    p = deepcopy(PROFILES[contract.id])
    outcome = dict(change=p["change"], recheck=p["recheck"], confirm=contract.exit[0],
                   require_all=p["checks"])
    notes = "\n".join(f'[{LABELS[n["source"]]}] {n["text"]}' for n in p["notes"])
    keys = [r if isinstance(r, str) else r["signal"] for r in p["checks"]]
    signed = {}
    if contract.id == "steadytray":
        # Internal segment reference and displacement along the same initial x axis.
        # No scalar velocity input is exposed to the planner.
        signed = {"segment_vx_mps": ("segment_x_m", 1)}
        keys.extend(("segment_vx_mps", "segment_x_m"))
    return replace(contract,
                   observations=tuple(dict.fromkeys([*contract.observations, *keys])),
                   action_space=dict(contract.action_space, expected_outcome=outcome),
                   expected_effects=signed, limits=dict(p["limits"], cadence=p["cadence"]),
                   failure_modes=tuple(p["failures"]), notes=notes if with_notes else "")


def check_outcome(candidate, signals, step):
    """Offline postcondition audit. An exit event alone only triggers review."""
    c = candidate.contract
    goal = c.action_space["expected_outcome"]
    rules = (*c.maintain, *goal["require_all"], goal["confirm"])
    # Unlike the upstream scalar shorthand, measured distances need explicit units.
    signals = dict(signals)
    for r in rules:
        if isinstance(r, dict) and "unit" in r:
            value = signals.get(r["signal"])
            if not isinstance(value, dict) or "error" not in value:
                signals[r["signal"]] = None
    probe = replace(candidate, contract=replace(c, entry=(), maintain=rules, exit=()))
    ev = Evaluation(step)
    ev.conditions(probe, signals, active=True)
    missing = {r["predicate"].removeprefix("maintain."): r["status"]
               for r in ev.blocked(candidate.id)}
    status = "fail" if "fail" in missing.values() else "unknown" if missing else "pass"
    return dict(status=status, unconfirmed=missing)


def snapshot(reg):
    contracts = reg.contracts()
    if contracts.keys() != PROFILES.keys():
        raise ValueError("Contract profile coverage mismatch")
    provenance = {k: dict(references=p["refs"], notes=p["notes"] if contracts[k]["notes"] else [])
                  for k, p in PROFILES.items()}
    return dict(state="offline_review", scene=SCENE, contracts=contracts,
                digest=digest(contracts), sources=SOURCES, provenance=provenance)
