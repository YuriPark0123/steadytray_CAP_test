"""Evaluate the carry reference in isolated, seeded scenes. No LLM calls or hardware control."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def evaluate(seed, args):
    # Separate processes keep MuJoCo renderers, task_config and policy state independent.
    with TemporaryDirectory() as tmp:
        report = Path(tmp) / "episode.json"
        cmd = [sys.executable, str(HERE / "run_chain.py"), "--seed", str(seed), "--out", str(report)]
        if args.policy:
            cmd.extend(["--policy", args.policy])
        if args.program:
            cmd.extend(["--program", args.program])
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              env=dict(os.environ, OPENBLAS_NUM_THREADS="1", LP_NUM_THREADS="2"))
        if not report.exists() or proc.returncode not in (0, 1):
            return dict(seed=seed, success=False, error=f"exit {proc.returncode}: {(proc.stdout + proc.stderr)[-800:]}")
        result = json.loads(report.read_text())
        (args.out / f"seed_{seed}.json").write_text(json.dumps(result, indent=1) + "\n")
        grasp = next((e["out"] for e in result["trace"] if e["fn"] == "grasp_tray"), None)
        return dict(seed=seed, grasp=grasp, **{k: result[k] for k in
                    ("success", "error", "policy", "layout", "carry", "desk_contacts", "tray_vision")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--policy")
    parser.add_argument("--program")
    parser.add_argument("--out", type=Path, default=HERE / "results/chain_sweep")
    args = parser.parse_args()
    if args.episodes < 1 or args.workers < 1:
        parser.error("episodes and workers must both be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = range(args.seed, args.seed + args.episodes)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda seed: evaluate(seed, args), seeds))
    count = sum(r["success"] for r in results)
    summary = dict(success=count, total=len(results), episodes=results)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for r in results:
        if not r["success"]:
            print("failed", r["seed"], r["error"] or "independent carry check failed")
    print(f"Carried successfully in {count}/{len(results)} episodes")
    return int(count != len(results))


if __name__ == "__main__":
    raise SystemExit(main())
