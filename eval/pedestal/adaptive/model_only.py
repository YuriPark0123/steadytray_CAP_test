"""Optional local spool for isolated, tool-free inference. No simulation or action dispatch."""
import json
import os
import signal
import subprocess
from pathlib import Path
import sys
import time


def infer(prompt):
    import astra_llm
    spec = ("MuJoCo tray planning. Return exactly one compact JSON decision as the string "
            "inside the code field, without markdown or executable code. Follow the "
            "RoboBRIDGE-X decision format below. One selection only.\n"+prompt)
    result = astra_llm.generate(spec, "Select the next grasp for the simulated tray task above.",
                                astra_llm.DEFAULT_ASTRA)
    return dict(answer=result['text'], model=astra_llm.DEFAULT_ASTRA, client=result['client'])


def publish(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("x") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)
    tmp.replace(path)


def cancellable(prompt, cancelled):
    """Isolate one tool-free client so an obsolete request can be torn down."""
    if cancelled():
        return {"cancelled":True}
    with subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--single"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          start_new_session=True, text=True) as child:
        payload=json.dumps(prompt)
        try:
            deadline=time.monotonic()+190
            while not cancelled():
                try:
                    out,_=child.communicate(payload,timeout=.025)
                    if child.returncode:
                        raise RuntimeError("planner process failed")
                    return json.loads(out)
                except subprocess.TimeoutExpired:
                    payload=None
                if time.monotonic()>deadline:
                    raise TimeoutError("planner timed out")
            return {"cancelled":True}
        finally:
            if child.poll() is None:
                try:
                    os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()


if __name__ == '__main__':
    if sys.argv[1]=='--single':
        try:
            print(json.dumps(infer(json.load(sys.stdin))))
        except Exception as exc:
            print(json.dumps(dict(error=str(exc)[:300])))
        sys.exit()
    root=Path(sys.argv[1]).resolve(strict=True)
    deadline=time.monotonic()+480
    completed=0
    while time.monotonic()<deadline and completed<12 and not (root/'done').exists():
        for req in sorted(root.glob('*.request')):
            result=req.with_suffix(".reply")
            if result.exists() or req.is_symlink() or req.stat().st_size>48000:
                continue
            start=time.monotonic()
            try:
                text=json.loads(req.read_text())['prompt']
                if not text.startswith('Choose a controller for the current observable subgoal.'):
                    raise ValueError('not a selector prompt')
                response=cancellable(text,req.with_suffix(".cancel").exists)
            except Exception as exc:
                response=dict(error=str(exc)[:300])
            response['worker_s']=round(time.monotonic()-start,3)
            publish(result,response)
            completed+=1
            print(req.stem, response.get("model",response.get("error")), response['worker_s'],flush=True)
        time.sleep(.025)
