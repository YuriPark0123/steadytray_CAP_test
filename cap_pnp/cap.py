"""Code as Policies: an LLM writes the task program against api.py, we check it and execute it.

Backends
  anthropic : LLM via the Anthropic Messages API (needs ANTHROPIC_API_KEY and --model / $CAP_MODEL)
  file      : replay a previously generated program (programs/*.py) - this is how a run is reproduced exactly
Every generated program is saved with its prompt hash so the real robot can execute the identical code.
"""
import ast, hashlib, json, os, re, textwrap, time, urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT_FILE = os.path.join(HERE, "prompts", "cap_system.md")
ALLOWED_CALLS = {"guarded_pick", "detect", "refresh_grasp", "plan_side_grasp", "plan_place", "go_ready", "go_home", "move_palm", "move_palm_relative",
                 "set_hand", "release_object", "lower_until_contact", "wait", "tactile", "is_grasped", "register_held", "release_held", "on_tray", "log", "fail", "walk", "approach",
                 "Pose", "range", "len", "abs", "min", "max", "round", "float", "int", "print", "enumerate", "list",
                 "dict", "sum", "any", "all", "isinstance", "str", "zip", "sorted"}


CARRY_CALLS = {"pick_can", "align_to_tray", "grasp_tray", "carry_walk"}


def system_prompt(carry=False):
    with open(PROMPT_FILE) as f:
        prompt = f.read()
    if carry:
        with open(os.path.join(HERE, "prompts", "cap_carry.md")) as f:
            prompt += "\n" + f.read()
    return prompt


def extract_code(text):
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    return textwrap.dedent(m[0] if m else text).strip() + "\n"


def check_program(code, carry=False):
    """Static checks: parses, no imports / dunder access / exec, only API + builtin calls (np.* allowed)."""
    allowed = ALLOWED_CALLS | CARRY_CALLS if carry else ALLOWED_CALLS
    tree = ast.parse(code)
    defined = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.With, ast.AsyncFunctionDef, ast.Lambda)):
            raise ValueError(f"forbidden syntax: {type(n).__name__} (line {n.lineno})")
        if isinstance(n, ast.Attribute) and n.attr.startswith("_"):
            raise ValueError(f"forbidden attribute {n.attr} (line {n.lineno})")
        if isinstance(n, ast.Name) and n.id.startswith("__"):
            raise ValueError(f"forbidden name {n.id}")
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name) and f.id not in allowed and f.id not in defined:
                raise ValueError(f"call to unknown function {f.id}() (line {n.lineno})")
            if isinstance(f, ast.Attribute):
                root = f
                while isinstance(root, ast.Attribute):
                    root = root.value
                if isinstance(root, ast.Name) and root.id in ("os", "sys", "subprocess", "open", "eval", "exec"):
                    raise ValueError(f"forbidden call on {root.id}")
    return True


class AnthropicLLM:
    def __init__(self, model=None, max_tokens=4000):
        model = model or os.environ.get("CAP_MODEL")
        if not model:
            raise RuntimeError("set --model or $CAP_MODEL to the model id to use")
        self.key = os.environ.get("ANTHROPIC_API_KEY")
        if not self.key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set; use --backend file to replay a saved program")
        self.model, self.max_tokens = model, max_tokens

    def __call__(self, system, user):
        body = json.dumps(dict(model=self.model, max_tokens=self.max_tokens, system=system,
                               messages=[dict(role="user", content=user)])).encode()
        req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body, method="POST", headers={
            "x-api-key": self.key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            out = json.loads(r.read())
        return "".join(b.get("text", "") for b in out["content"])


def generate(instruction, backend="anthropic", model=None, program_file=None, save_dir=None, *, carry=False):
    """Returns (code, meta). The generated program is saved to save_dir for exact replay."""
    sysmsg = system_prompt(carry)
    phash = hashlib.sha256((sysmsg + "\n" + instruction).encode()).hexdigest()[:12]
    if backend == "file":
        code = open(program_file).read()
        meta = dict(backend="file", source=os.path.relpath(program_file, HERE), prompt_hash=phash)
    else:
        llm = AnthropicLLM(model)
        t0 = time.time()
        text = llm(sysmsg, f"Instruction: {instruction}\nWrite the program.")
        code = extract_code(text)
        meta = dict(backend="anthropic", model=llm.model, prompt_hash=phash, latency_s=round(time.time() - t0, 2))
    check_program(code, carry=carry)
    if save_dir and backend != "file":
        os.makedirs(save_dir, exist_ok=True)
        p = os.path.join(save_dir, f"gen_{phash}_{int(time.time())}.py")
        with open(p, "w") as f:
            f.write(f"# generated by {meta}\n# instruction: {instruction!r}\n" + code)
        meta["saved"] = p
    return code, meta


def execute(code, api):
    """Run the program with only the API in scope. Returns (success, error message)."""
    from api import TaskFailure
    import builtins
    ns = api.namespace()
    ns["__builtins__"] = {k: getattr(builtins, k) for k in ALLOWED_CALLS if hasattr(builtins, k)}
    ns["__builtins__"]["Exception"] = Exception          # programs may catch planning failures
    try:
        exec(compile(code, "<cap_program>", "exec"), ns)
        return True, None
    except TaskFailure as e:
        return False, f"TaskFailure: {e}"
    except Exception as e:  # program bug
        return False, f"{type(e).__name__}: {e}"
