"""Write, test, fix: the AI writes Python code and tests, Dofit runs the tests, and sends the
failures back so the AI can correct its code. Used by `dofit code` and the window's
"Test & fix" button.

  dofit code "a function that parses durations like 1h30m" [--tests my_tests.py] [--tries 3]
             [--server http://127.0.0.1:8080/v1] [--model NAME] [--out solution.py] [--yes]

Why: local models write plausible code that is often subtly wrong (a coding contest on an
8 GB laptop, results/coding-contest-2026-12-20.md: the best model failed 5 of 35 everyday
tasks). Running the code catches most of that before anyone relies on it.

Safety: the code is written by an AI and is run on this computer. On Linux with bubblewrap
(`bwrap`) it runs in a closed sandbox: no network, no access to your files (only its own
temporary folder), time and memory limits. Elsewhere there is no sandbox, only a temporary
folder and a time limit, so Dofit asks before every run (`--yes` skips the question).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

TIMEOUT = 30            # seconds for one test run
MEMORY_MB = 2000        # address space limit where the system supports it
OUTPUT_TAIL = 3000      # characters of test output sent back to the AI

PROMPT = """Write Python 3 code for the task below, using only the standard library.
Reply with exactly two code blocks and nothing between them that is not explanation:
1. ```python  the solution, a module named solution.py
2. ```python  the tests, a module named test_solution.py: start with `from solution import *`,
   then several functions named test_... that use plain assert statements, covering normal
   cases and edge cases. Make each assert check one exact expected value.

Task:
{task}"""

PROMPT_USER_TESTS = """Write Python 3 code for the task below, using only the standard library,
as a module named solution.py. It must pass these tests (test_solution.py, they import from
solution):
```python
{tests}
```
Reply with one code block: the complete solution.py.

Task:
{task}"""

FIX = """{task_part}Your last version:
{code}
Running the tests gave this result:
```
{output}
```
Find the cause. A test can be wrong too: work out by hand, step by step, what the failing test really
sets up and what the right result is. If the solution is wrong, fix the solution; if a test expects a
wrong value, fix that test. Reply with {what} (complete files, not only the changed lines)."""

NO_ROOM = ("the AI used all its room while thinking and wrote no answer (the context is too small for "
           "this task: start the model with a larger context, e.g. 16384)")

# Runs inside the temporary folder: imports the tests, calls every test_ function, and prints a
# JSON summary as the last line. Module-level asserts count as one test.
HARNESS = r'''
import json, sys, traceback
sys.path.insert(0, ".")
passed, failed, lines = 0, [], []
try:
    import test_solution as T
    names = [n for n in dir(T) if n.startswith("test") and callable(getattr(T, n))]
    if not names:
        passed = 1
    for n in sorted(names, key=lambda n: getattr(getattr(T, n), "__code__", None).co_firstlineno if hasattr(getattr(T, n), "__code__") else 0):
        try:
            getattr(T, n)()
            passed += 1
        except Exception as e:
            failed.append(n)
            tb = traceback.extract_tb(e.__traceback__)[-1]
            lines.append(f"FAILED {n}: {type(e).__name__}: {e}  (line {tb.lineno}: {tb.line})")
except BaseException as e:
    failed.append("loading the modules")
    lines.append("ERROR while loading solution.py / test_solution.py:\n" + traceback.format_exc(limit=3))
print("\n".join(lines))
print(json.dumps({"passed": passed, "failed": failed}))
'''


class Refused(Exception):
    """The user did not allow running the code without a sandbox."""


_SANDBOX = {}


def sandbox_kind():
    """'bwrap' when a working bubblewrap sandbox is available (Linux), else None."""
    if "kind" not in _SANDBOX:
        kind = None
        exe = shutil.which("bwrap") if sys.platform.startswith("linux") else None
        if exe:
            try:
                r = subprocess.run([exe, "--ro-bind", "/", "/", "--unshare-all", "true"],
                                   capture_output=True, timeout=10)
                kind = "bwrap" if r.returncode == 0 else None   # e.g. blocked user namespaces
            except (OSError, subprocess.SubprocessError):
                pass
        _SANDBOX["kind"] = kind
    return _SANDBOX["kind"]


def _python():
    return os.path.realpath(sys.executable)


def _bwrap_cmd(work, timeout):
    py = _python()
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
           "--ro-bind", "/usr", "/usr", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    for d in ("/lib", "/lib64", "/bin", "/sbin"):
        if os.path.islink(d):
            cmd += ["--symlink", os.readlink(d), d]
        elif os.path.isdir(d):
            cmd += ["--ro-bind", d, d]
    for d in {sys.base_prefix, os.path.dirname(os.path.dirname(py))}:   # Python outside /usr
        if d and not d.startswith("/usr") and os.path.isdir(d):
            cmd += ["--ro-bind", d, d]
    cmd += ["--bind", work, "/w", "--chdir", "/w", "--setenv", "HOME", "/w"]
    if shutil.which("prlimit"):
        cmd += ["prlimit", f"--as={MEMORY_MB * 2**20}", f"--cpu={timeout}"]
    return cmd + [py, "-I", "harness.py"]


def _limits():                       # POSIX without a sandbox: memory and CPU limits
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_MB * 2**20,) * 2)
        resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT,) * 2)
    except (ImportError, ValueError, OSError):
        pass


def run_tests(solution, tests, ask=None, timeout=TIMEOUT):
    """Run tests against solution. Returns dict(passed, failed: [names], output, sandbox).
    Without a sandbox, ask() must return True first, else Refused is raised."""
    kind = sandbox_kind()
    if kind is None and not (ask and ask()):
        raise Refused("not run: no sandbox on this system and running was not allowed")
    if not re.search(r"^\s*(from\s+solution\s+import|import\s+solution)", tests, re.M):
        tests = "from solution import *\n" + tests
    with tempfile.TemporaryDirectory(prefix="dofit-code-") as work:
        for name, text in (("solution.py", solution), ("test_solution.py", tests), ("harness.py", HARNESS)):
            with open(os.path.join(work, name), "w", encoding="utf-8") as f:
                f.write(text)
        if kind == "bwrap":
            cmd, opts = _bwrap_cmd(work, timeout), {}
        else:
            cmd = [_python(), "-I", "harness.py"]
            env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "TEMP", "TMP") if k in os.environ}
            opts = dict(cwd=work, env=env)
            if os.name == "posix":
                opts["preexec_fn"] = _limits
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 5,
                               stdin=subprocess.DEVNULL, **opts)
            out = (p.stdout + ("\n" + p.stderr if p.stderr.strip() else "")).strip()
        except subprocess.TimeoutExpired:
            return dict(passed=0, failed=["timeout"], sandbox=kind,
                        output=f"Stopped after {timeout} s: the code or a test runs too long (endless loop?).")
    lines = out.splitlines()
    try:
        summary = json.loads(lines[-1])
        body = "\n".join(lines[:-1]).strip()
    except (IndexError, ValueError):
        summary, body = {"passed": 0, "failed": ["crash"]}, out or "the test run crashed without output"
    if "MemoryError" in body or "Cannot allocate memory" in body:
        body += f"\n(memory limit: {MEMORY_MB} MB)"
    return dict(passed=summary["passed"], failed=summary["failed"], sandbox=kind,
                output=body or "all tests passed")


def code_blocks(text):
    """Python code blocks of an answer: blocks marked as another language (```text, ```bash ...)
    and blocks that are not valid Python (a table drawn as an example) are left out."""
    out = []
    for lang, body in re.findall(r"```[ \t]*([\w+-]*)[^\n]*\n(.*?)```", text, re.S):
        if lang.lower() not in ("", "python", "py", "python3"):
            continue
        body = body.strip("\n")
        try:
            compile(body, "<answer>", "exec")
        except (SyntaxError, ValueError):
            if lang == "":           # unmarked and not Python: an example, not code
                continue
        out.append(body)
    return out


def split_answer(text):
    """(solution, tests) from an answer with two code blocks; tests is None if missing."""
    blocks = [b for b in code_blocks(text) if b.strip()]
    if not blocks:
        return None, None
    tests = [b for b in blocks if re.search(r"^\s*(from\s+solution\s+import|import\s+solution)", b, re.M)
             or re.search(r"^\s*def\s+test", b, re.M)]
    rest = [b for b in blocks if b not in tests]
    solution = max(rest, key=len) if rest else (blocks[0] if len(blocks) > 1 else blocks[0])
    return solution, (tests[-1] if tests and tests[-1] is not solution else None)


def _replaces_badly(old, new):
    """New tests that are not valid Python, or keep less than half of the test functions
    (the AI sent only the changed ones), while the old ones are valid."""
    def ok(code):
        try:
            compile(code, "test_solution.py", "exec")
            return True
        except (SyntaxError, ValueError):
            return False
    return ok(old) and (not ok(new) or count_tests(new) * 2 < count_tests(old))


def count_tests(tests):
    return len(re.findall(r"^\s*def\s+test\w*\s*\(", tests or "", re.M)) or (1 if "assert" in (tests or "") else 0)


def solve(task, chat, tries=3, user_tests=None, ask=None, log=print, stop=lambda: False):
    """The write-test-fix loop. chat(messages) -> answer text. Returns a report dict:
    ok, tries, solution, tests, passed, failed, output, sandbox, tests_by ("you" or "AI"), note."""
    messages = [{"role": "user", "content": PROMPT_USER_TESTS.format(task=task, tests=user_tests)
                 if user_tests else PROMPT.format(task=task)}]
    what = "the solution in one code block" if user_tests else "both code blocks"
    rep = dict(ok=False, tries=0, solution=None, tests=user_tests, passed=0, failed=[], output="",
               sandbox=sandbox_kind(), tests_by="you" if user_tests else "AI", note="")
    first_count = None
    for attempt in range(1, tries + 1):
        if stop():
            rep["note"] = "stopped"
            break
        log(f"Attempt {attempt}: asking the AI ...")
        try:
            answer = chat(messages)
        except Exception as e:
            from .cloud import is_context_error
            if not is_context_error(e):
                raise
            log("  Stopped: " + NO_ROOM + ".")
            rep["note"], rep["tries"] = NO_ROOM, attempt
            break
        solution, tests = split_answer(answer)
        if user_tests:
            tests = user_tests
            if solution is None:
                blocks = code_blocks(answer)
                solution = max(blocks, key=len) if blocks else None
        elif tests is None and rep["tests"]:
            tests = rep["tests"]                       # the AI only resent the solution
        elif rep["tests"] and tests and _replaces_badly(rep["tests"], tests):
            log("  The AI's new tests were broken or only a part of the file: keeping the previous tests.")
            tests = rep["tests"]
        rep.update(tries=attempt, solution=solution or rep["solution"], tests=tests or rep["tests"])
        if not solution or not tests:
            if not answer.strip() and getattr(chat, "no_room", False):
                log("  Stopped: " + NO_ROOM + ".")
                rep["note"] = NO_ROOM
                break
            msg = "The answer did not contain " + ("a code block." if not solution else "the tests code block.")
            log("  " + msg)
            messages = messages[:1] + [{"role": "user", "content": f"{msg} Reply again with {what}."}]
            continue
        n = count_tests(tests)
        if first_count is None:
            first_count = n
        r = run_tests(solution, tests, ask=ask)
        rep.update(passed=r["passed"], failed=r["failed"], output=r["output"], sandbox=r["sandbox"])
        if not r["failed"]:
            rep["ok"] = True
            log(f"  {r['passed']} of {r['passed']} tests passed.")
            if not user_tests and n < max(3, first_count):
                rep["note"] = (f"only {n} test function(s)" if n < 3 else
                               f"the AI removed tests while fixing ({first_count} -> {n})")
            break
        log(f"  {r['passed']} passed, {len(r['failed'])} failed: {', '.join(r['failed'][:5])}")
        code = f"```python\n# solution.py\n{solution}\n```\n" + ("" if user_tests else f"```python\n# test_solution.py\n{tests}\n```\n")
        messages = [{"role": "user", "content": FIX.format(task_part=messages[0]["content"] + "\n\n", code=code,
                                                            output=r["output"][-OUTPUT_TAIL:], what=what)}]
    return rep


def chat_function(kind, base, key, model, system="", stop=None, think=False):
    """chat(messages) -> text, through the same connection code as the chat window.
    On a local server thinking is switched off (think=False): measured on 35 tasks with Qwen3.6,
    Test & fix without thinking got 32 right at ~48 s per task, while thinking took minutes per
    attempt and filled an 8k context before any code was written. chat.no_room is True after an
    answer that was only thinking."""
    from . import cloud
    extra = {"chat_template_kwargs": {"enable_thinking": bool(think)}}

    def chat(messages):
        text, thought, info = [], 0, {}
        for what, t in cloud.stream_chat(kind, base, key, model, messages, system, stop=stop,
                                         extra=extra, info=info):
            if what == "text":
                text.append(t)
            else:
                thought += len(t)
        empty = not "".join(text).strip()
        chat.no_room = empty and (thought > 0 or info.get("finish") == "length")
        return "".join(text)
    chat.no_room = False
    return chat


def report_text(rep):
    where = ("in a closed sandbox (no network, no access to your files)" if rep["sandbox"] == "bwrap"
             else "WITHOUT a sandbox, in a temporary folder")
    if rep["ok"]:
        head = f"PASSED: {rep['passed']} tests passed after {rep['tries']} attempt(s), run {where}."
    elif rep["note"] == "stopped":
        head = "Stopped."
    else:
        head = (f"NOT PASSED after {rep['tries']} attempt(s): {rep['passed']} passed, "
                f"{len(rep['failed'])} failed. Do not use this code without checking it.")
    lines = [head]
    if rep["tests_by"] == "AI":
        lines.append("The tests were written by the AI too: read them, they show what was checked.")
    if rep["note"] == NO_ROOM:
        lines.append(f"Why: {NO_ROOM}.")
    elif rep["note"] and rep["note"] != "stopped":
        lines.append(f"Warning: {rep['note']}; the check is weaker than it looks.")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dofit code", description=__doc__.split("\n\n")[0])
    ap.add_argument("task", nargs="?", help="what the code should do (or use --task-file)")
    ap.add_argument("--task-file", help="read the task from this file")
    ap.add_argument("--tests", metavar="FILE", help="your own tests (test functions with assert, importing from solution)")
    ap.add_argument("--tries", type=int, default=3, help="attempts before giving up (default %(default)s)")
    ap.add_argument("--server", default="http://127.0.0.1:8080/v1",
                    help="OpenAI-compatible server: dofit run (default %(default)s), "
                         "LM Studio http://127.0.0.1:1234/v1, Ollama http://127.0.0.1:11434/v1")
    ap.add_argument("--model", default="local", help="model name, for servers that need one")
    ap.add_argument("--key", default=os.environ.get("DOFIT_API_KEY", ""), help="API key, if the server needs one")
    ap.add_argument("--out", metavar="FILE", help="save the solution here (only when the tests pass)")
    ap.add_argument("--yes", action="store_true", help="where there is no sandbox, run without asking")
    a = ap.parse_args(argv)
    task = open(a.task_file, encoding="utf-8").read() if a.task_file else a.task
    if not task:
        ap.error("give a task, e.g. dofit code \"a function that ...\"")
    user_tests = open(a.tests, encoding="utf-8").read() if a.tests else None
    if sandbox_kind() is None:
        print("Note: no sandbox on this system (only Linux with bubblewrap has one). The AI's code would run\n"
              "      as you, with access to your files and the network, in a temporary folder.")

    def ask():
        if a.yes:
            return True
        if not sys.stdin.isatty():
            return False
        return input("Run the AI's code on this computer without a sandbox? [y/N] ").strip().lower() in ("y", "yes")

    chat = chat_function("openai", a.server, a.key, a.model)
    try:
        rep = solve(task, chat, tries=a.tries, user_tests=user_tests, ask=ask, log=lambda m: print(m))
    except Refused as e:
        sys.exit(str(e))
    except OSError as e:
        sys.exit(f"Could not reach the AI at {a.server}: {e}. Start one with `dofit run MODEL`, or use --server.")
    if rep["solution"]:
        print("\n# solution.py\n" + rep["solution"])
    if rep["tests"] and rep["tests_by"] == "AI":
        print("\n# test_solution.py\n" + rep["tests"])
    if not rep["ok"] and rep["output"]:
        print("\n# last test output\n" + rep["output"][-OUTPUT_TAIL:])
    print("\n" + report_text(rep))
    if a.out and rep["ok"]:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(rep["solution"] + "\n")
        print(f"Saved {a.out}")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
