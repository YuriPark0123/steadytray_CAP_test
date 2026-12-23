"""Run with eval/realtime/run.sh. Deterministic on this MuJoCo installation."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
FORCES=(0,2,2.5,3,3.5)
PUSHES=[(5.1,0),(5.1,5),(5.1,-5),(5.1,9),(5.1,-9),(4.5,8),(4.5,-8),
        (4.9,6),(4.9,-6),(5.6,7.5),(5.6,-7.5)]


def summarize(root):
    records=[]
    for active in (0,1):
        for force in FORCES:
            trial=json.loads((root/f"grip/{active}-{force}/load.json").read_text())
            transfer=next(e for e in trial["events"] if e["phase"]=="transfer")
            records.append(dict(stage="grip",active=bool(active),force_N=force,
                                stop=trial["stop"],center_mm=trial.get("center_mm"),
                                added_mm=transfer["squeeze_mm"],peak_tilt=transfer["peak_tilt"],
                                passed=bool(not trial["stop"] and trial["center_mm"]<=20
                                            and trial["tilt_deg"]<10 and abs(trial["height_error_mm"])<20)))
        for onset,push in PUSHES:
            directory=root/f"carry/{active},{push},{onset}"
            result=json.loads((directory/"transport.json").read_text())
            changes=json.loads((directory/"corrections.json").read_text())
            records.append(dict(stage="carry",active=bool(active),force_N=push,onset=onset,
                                holdout=onset in (4.9,5.6),stop=result["stop"],
                                retreat_mm=-result["dx"],lateral_mm=result["max_abs_y_mm"],
                                yaw_deg=result["yaw"],tray_deg=result["tilt"],drift_mm=result["drift"],
                                min_speed_scale=min([1.]+[x["speed_scale"] for x in changes]),
                                peak_elbow_rad=max([0.]+[abs(x["roll_offset_rad"]) for x in changes]),
                                passed=bool(not result["stop"] and result["max_abs_y_mm"]<=100
                                            and abs(result["yaw"])<=30)))
    (root/"summary.json").write_text(json.dumps(records,indent=1))


if __name__=="__main__":
    from slip_trial import trial
    from transport import carry
    root=Path(sys.argv[1]).resolve()
    root.mkdir(parents=True,exist_ok=False)
    for active in (0,1):
        for force in FORCES:
            trial(root/f"grip/{active}-{force}",force,bool(active))
        for onset,push in PUSHES:
            carry(HERE/'results/exchange',output=root/f"carry/{active},{push},{onset}",
                  enabled=bool(active),push=push,onset=onset)
    summarize(root)
