"""Release both Revo2 grips without taking arm or locomotion control."""
import argparse
import time

import numpy as np

import bottle_to_tray as tray


SIDES = ("right", "left")
FLEX = [0, 2, 3, 4, 5]  # motor 1 rotates the thumb, so preserve its measured position


def open_both(hands):
    targets = {}
    for side in SIDES:
        pos = hands.get(side)
        tray.Task.validate_handle_reading(side, pos)
        targets[side] = pos.copy()
        targets[side][FLEX] = 0

    # One position command per hand cancels squeeze mode. Do not rotate the
    # thumbs, retract the arms, or force a stalled finger with repeated commands.
    for side in SIDES:
        hands.set(side, targets[side], speed=300)

    deadline = time.monotonic() + 5.
    stable = 0
    while True:
        time.sleep(.1)
        opened = True
        report = []
        for side in SIDES:
            pos, _, states = hands.status(side)
            tray.Task.validate_handle_reading(side, pos)
            report.append(f"{side} 위치 {pos.astype(int).tolist()} 상태 {states}")
            if (np.max(pos[FLEX]) > 50 or len(states) != 6
                    or any(state != "Idle" for state in states)):
                opened = False
        stable = stable + 1 if opened else 0
        if stable >= 2:
            tray.log("양손 펴짐 확인 · " + " / ".join(report))
            return
        if time.monotonic() >= deadline:
            raise tray.Abort("양손 펴짐 미확인 · 추가 명령 없음 · " + " / ".join(report))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="open_hands.sh", allow_abbrev=False,
        description="Revo2 양손만 펴고 엄지 회전은 유지합니다. 팔·몸체·보행 명령은 보내지 않습니다.")
    parser.add_argument("--supported", action="store_true",
        help="몸체와 양팔, 트레이가 각각 지지되고 손가락과 주변에 움직일 공간이 있음을 확인한 뒤 실행")
    if not parser.parse_args(argv).supported:
        parser.print_help()
        return 2
    try:
        with tray.live_session():
            hands = tray.Hands(True)
            try:
                open_both(hands)
            finally:
                hands.stop()
    except KeyboardInterrupt:
        tray.log("중단 · 양손이 모두 펴졌는지 현장에서 확인하세요.")
        return 130
    except Exception as exc:
        tray.log(f"양손 해제 미확인 · {type(exc).__name__} {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
