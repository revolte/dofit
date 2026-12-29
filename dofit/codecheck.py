"""Write, test, fix: the AI writes code (Python, JavaScript, C or C++) and tests, Dofit runs the tests, and sends the
failures back so the AI can correct its code. Used by `dofit code` and the window's
"Test & fix" button.

  dofit code "a function that parses durations like 1h30m" [--lang auto|python|javascript|c|cpp]
             [--tests my_tests.py] [--tries 3]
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
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

TIMEOUT = 30            # seconds for one test run
MEMORY_MB = 2000        # address space limit where the system supports it
OUTPUT_TAIL = 3000      # characters of test output sent back to the AI

# Languages: Python, JavaScript (Node.js), C and C++. For Python the prompts are exactly the
# ones measured in results/coding-contest-2026-12-20.md.
LANGS = {
    "python": dict(
        name="Python 3", fence="python", sol="solution.py", test="test_solution.py", comment="#",
        fences=("", "python", "py", "python3"), tool=None,
        sol_desc="a module named solution.py",
        test_desc="a module named test_solution.py: start with `from solution import *`,\n"
                  "   then several functions named test_... that use plain assert statements, covering normal\n"
                  "   cases and edge cases. Make each assert check one exact expected value.",
        tests_rule="Start with `from solution import *`, then several functions\nnamed test_... with plain "
                   "assert statements, each checking one exact expected value.",
        imports="they import from solution",
        note="""If the task is a whole program (it reads input and prints output), put the work in a function
the tests can call, for example solve(text) -> str, and run the program only under
`if __name__ == "__main__":`.
""",
        test_line=r"^\s*(from\s+solution\s+import|import\s+solution)|^\s*def\s+test",
        count=r"^\s*def\s+test\w*\s*\("),
    "javascript": dict(
        name="JavaScript (Node.js)", fence="javascript", sol="solution.js", test="test_solution.js", comment="//",
        fences=("", "javascript", "js", "node", "cjs", "mjs"), tool=("node",),
        sol_desc="solution.js, exporting its functions with module.exports = { ... }",
        test_desc="test_solution.js: start with `const assert = require('assert');` and\n"
                  "   `const { ... } = require('./solution');`, then several tests written as\n"
                  "   test('what it checks', () => { assert.strictEqual(actual, expected); });  (test() is given:\n"
                  "   do not define it; use assert.deepStrictEqual for arrays and objects), covering normal cases and edge cases.\n"
                  "   Make each assert check one exact expected value.",
        tests_rule="Start with `const assert = require('assert');` and `const { ... } = require('./solution');`,\n"
                   "then several tests written as test('what it checks', () => { ... }); (test() is given: do not\ndefine it) with "
                   "assert.strictEqual / assert.deepStrictEqual, each checking one exact expected value.",
        imports="they require ./solution",
        note="""Use only Node's built-in modules. If the task is a whole program (it reads input and prints output), put
the work in a function the tests can call, for example solve(text) -> string, and run the program only
under `if (require.main === module)`.
""",
        test_line=r"require\(\s*['\"]\./solution|from\s+['\"]\./solution|^\s*(test|it)\s*\(",
        count=r"^\s*(?:test|it)\s*\(\s*['\"`]"),
    "c": dict(
        name="C (C17)", fence="c", sol="solution.c", test="test_solution.c", comment="//",
        fences=("", "c", "h"), tool=("gcc", "cc"),
        sol_desc="solution.c (if it needs main(), put main inside #ifndef DOFIT_TEST ... #endif)",
        test_desc="test_solution.c: start with `#include \"solution.c\"` and `#include <assert.h>`,\n"
                  "   then several functions void test_what_it_checks(void) that use assert(...), covering normal\n"
                  "   cases and edge cases, and no main() (Dofit adds one). Make each assert check one exact\n"
                  "   expected value.",
        tests_rule="Start with `#include \"solution.c\"` and `#include <assert.h>`, then several functions\n"
                   "void test_what_it_checks(void) using assert(...), each checking one exact expected value,\n"
                   "and no main() (Dofit adds one).",
        imports="they #include \"solution.c\"",
        note="""If the task is a whole program (it reads input and prints output), put the work in functions the tests
can call, and put main() inside #ifndef DOFIT_TEST ... #endif.
""",
        test_line=r"#\s*include\s*\"solution\.c\"|^\s*(static\s+)?void\s+test_\w+\s*\(",
        count=r"^\s*(?:static\s+)?void\s+test_\w+\s*\(\s*(?:void)?\s*\)"),
}
LANGS["cpp"] = dict(LANGS["c"], name="C++ (C++20)", fence="cpp", sol="solution.cpp", test="test_solution.cpp",
                    fences=("", "cpp", "c++", "cc", "cxx", "hpp"), tool=("g++", "c++"),
                    sol_desc="solution.cpp (if it needs main(), put main inside #ifndef DOFIT_TEST ... #endif)",
                    test_desc=LANGS["c"]["test_desc"].replace("solution.c", "solution.cpp").replace("test_solution.c", "test_solution.cpp"),
                    tests_rule=LANGS["c"]["tests_rule"].replace("solution.c", "solution.cpp"),
                    imports="they #include \"solution.cpp\"",
                    test_line=r"#\s*include\s*\"solution\.cpp\"|^\s*(static\s+)?void\s+test_\w+\s*\(")
LANG_NAMES = {"python": "Python", "javascript": "JavaScript", "c": "C", "cpp": "C++"}

PROMPT = """Write {name} code for the task below, using only the standard library.
Reply with exactly two code blocks and nothing between them that is not explanation:
1. ```{fence}  the solution, {sol_desc}
2. ```{fence}  the tests, {test_desc}
{program_note}
Task:
{task}"""

PROGRAM_NOTE = LANGS["python"]["note"]

# Answers compared for the first attempt: on 48 contest problems 3 answers cut wrong PASSED
# results from 7 to 2 and raised correct ones from 29 to 32, at about twice the time.
ANSWERS = 3

PROMPT_USER_TESTS = """Write {name} code for the task below, using only the standard library,
as {sol_desc}. It must pass these tests ({test}, {imports}):
```{fence}
{tests}
```
Reply with one code block: the complete {sol}.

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

# Runs inside the temporary folder: imports the tests, runs every test_ function and every test
# class (unittest.TestCase, or a plain class like pytest's), and prints a JSON summary as the last
# line. Module-level asserts count as one test. A test that calls sys.exit() fails on its own and
# the others still run; a test class with no tests in it is a failure, not a pass.
HARNESS = r"""
import asyncio, inspect, json, sys, traceback, unittest
sys.path.insert(0, ".")
passed, failed, lines = 0, [], []


def line_of(obj):
    try:
        return inspect.getsourcelines(obj)[1]
    except (OSError, TypeError):
        return 0


def fail(name, e):
    failed.append(name)
    if isinstance(e, SystemExit):
        lines.append(f"FAILED {name}: the test called sys.exit({e.code!r}), which ends the test run; "
                     "call the code and check its result with assert instead")
        return
    tb = traceback.extract_tb(e.__traceback__)
    where = f"  (line {tb[-1].lineno}: {tb[-1].line})" if tb else ""
    lines.append(f"FAILED {name}: {type(e).__name__}: {e}{where}")


def call(fn):
    out = fn()
    if inspect.iscoroutine(out):          # async def test_...
        asyncio.run(out)


def run(name, fn):
    global passed
    try:
        call(fn)
        passed += 1
    except (Exception, SystemExit) as e:
        fail(name, e)


def run_testcase(cls):
    global passed
    for case in unittest.defaultTestLoader.loadTestsFromTestCase(cls):
        name = f"{cls.__name__}.{case._testMethodName}"
        result = unittest.TestResult()
        case.run(result)
        bad = result.errors + result.failures + [(c, "unexpected success") for c in result.unexpectedSuccesses]
        if not bad:
            if not result.skipped:
                passed += 1
            continue
        failed.append(name)
        text = bad[0][1].strip().splitlines()
        at = [l.strip().split(", ", 1)[-1] for l in text if "test_solution.py" in l]
        lines.append(f"FAILED {name}: {text[-1] if text else 'failed'}" + (f"  ({at[-1]})" if at else ""))


def hook(obj, name, meth):
    h = getattr(obj, name, None)
    if h is None:
        return
    try:
        h(meth)                            # pytest: setup_method(self, method)
    except TypeError:
        h()


def run_class(cls):                       # as pytest runs it: a new object for every test_ method
    methods = sorted((line_of(m), n) for n, m in vars(cls).items() if n.startswith("test") and callable(m))
    for _, n in methods:
        def one(n=n):
            obj = cls()
            meth = getattr(obj, n)
            hook(obj, "setup_method", meth)
            try:
                call(meth)
            finally:
                hook(obj, "teardown_method", meth)
        run(f"{cls.__name__}.{n}", one)


try:
    import test_solution as T
    found = []
    for n in dir(T):
        obj = getattr(T, n)
        if inspect.isclass(obj):
            # only classes written in the tests (not unittest.TestCase itself, or imported ones)
            if n.lower().startswith("test") and obj.__module__ == T.__name__:
                found.append((line_of(obj), n, obj))
        elif n.startswith("test") and callable(obj):
            found.append((line_of(obj), n, obj))
    for _, n, obj in sorted(found, key=lambda f: (f[0], f[1])):
        if inspect.isclass(obj) and issubclass(obj, unittest.TestCase):
            run_testcase(obj)
        elif inspect.isclass(obj):
            run_class(obj)
        else:
            run(n, obj)
    if not found:
        passed = 1                         # module-level asserts only, and they passed
    elif passed == 0 and not failed:
        failed.append("no tests")
        lines.append("No tests ran: the test classes contain no methods named test_...")
except BaseException as e:
    failed.append("loading the modules")
    lines.append("ERROR while loading solution.py / test_solution.py:\n" + traceback.format_exc(limit=3))
print("\n".join(lines))
print(json.dumps({"passed": passed, "failed": failed}))
"""


# JavaScript: test() collects the tests, then they run one by one (async ones too).
JS_HARNESS = r'''
const tests = [];
global.test = global.it = (name, fn) => tests.push([String(name), fn]);
global.describe = (name, fn) => fn();
(async () => {
  const lines = [], failed = [];
  let passed = 0;
  try {
    require("./test_solution.js");
  } catch (e) {
    console.log("ERROR while loading solution.js / test_solution.js:\n" +
                String((e && e.stack) || e).split("\n").slice(0, 6).join("\n"));
    console.log(JSON.stringify({passed: 0, failed: ["loading the modules"]}));
    return;
  }
  for (const [name, fn] of tests) {
    try { await fn(); passed++; }
    catch (e) {
      failed.push(name);
      const at = String((e && e.stack) || "").split("\n").find(l => l.includes("test_solution")) || "";
      lines.push(`FAILED ${name}: ${String((e && e.message) || e).split("\n").slice(0, 8).join(" ")}  ${at.trim()}`);
    }
  }
  if (!tests.length) passed = 1;          // top-level asserts only, and they passed
  console.log(lines.join("\n"));
  console.log(JSON.stringify({passed, failed}));
})();
'''

# C and C++: a main() that runs one test by name is added; each test runs in its own process,
# so a crash or a failed assert() stops only that test. Undefined behaviour (overflow, bad
# shifts, ...) is caught by -fsanitize=undefined where the compiler has it.
C_DRIVER = r'''
import json, re, subprocess, sys
CC, EXT, STD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open("test_solution." + EXT, encoding="utf-8").read()
names = re.findall(r"^\s*(?:static\s+)?void\s+(test_\w+)\s*\(\s*(?:void)?\s*\)", src, re.M)
calls = "".join('    if (!strcmp(argv[1], "%s")) { %s(); return 0; }\n' % (n, n) for n in names)
with open("runner." + EXT, "w") as f:
    f.write('#include "test_solution.%s"\n#include <string.h>\nint main(int argc, char **argv) {\n'
            '    if (argc < 2) return 2;\n%s    return 3;\n}\n' % (EXT, calls))
lines, failed, passed = [], [], 0
UB = ["-fsanitize=undefined", "-fno-sanitize-recover=undefined"]
build = lambda extra: subprocess.run([CC, STD, "-DDOFIT_TEST", "-g", "-O1", "-Wall"] + extra +
                                     ["runner." + EXT, "-o", "t", "-lm"], capture_output=True, text=True)
c = build(UB)
if c.returncode and ("ubsan" in c.stderr or "sanitize" in c.stderr or "ld returned" in c.stderr):
    c = build([])          # no checker library (MinGW gcc on Windows): compile without it
if c.returncode:
    failed.append("compiling")
    lines.append("ERROR while compiling solution." + EXT + " / test_solution." + EXT + ":\n" +
                 "\n".join(l for l in c.stderr.splitlines() if "error" in l or "^" in l or "|" in l
                           or "undefined reference" in l or "cannot find" in l)[:2500])
elif not names:
    failed.append("no tests")
    lines.append("No test functions found: write functions like void test_something(void).")
for n in ([] if failed else names):
    try:
        r = subprocess.run(["./t", n], capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            passed += 1
            continue
        why = (r.stderr.strip().splitlines() or ["exit code %d" % r.returncode])[-1]
        if r.returncode < 0:
            why = {-6: "assert failed or abort()", -11: "crashed (segmentation fault: null or bad pointer, or array index)",
                   -8: "crashed (arithmetic error, e.g. division by zero)"}.get(r.returncode, "killed by signal %d" % -r.returncode)
            err = [l for l in r.stderr.splitlines() if "ssert" in l or "runtime error" in l]
            why = err[-1] if err else why
        elif r.returncode >= 0xC0000000 and not r.stderr.strip():     # Windows exception codes
            why = {0xC0000409: "assert failed or abort()",
                   0xC0000005: "crashed (access violation: null or bad pointer, or array index)",
                   0xC0000094: "crashed (integer division by zero)",
                   0xC00000FD: "crashed (stack overflow: endless recursion?)"}.get(
                       r.returncode, "crashed (Windows error 0x%08X)" % r.returncode)
    except subprocess.TimeoutExpired:
        why = "stopped after 10 s (endless loop?)"
    failed.append(n)
    lines.append("FAILED %s: %s" % (n, why))
print("\n".join(lines))
print(json.dumps({"passed": passed, "failed": failed}))
'''


def tool_for(lang):
    """The program a language needs (node, gcc, g++), or None when it is missing."""
    tools = LANGS[lang]["tool"]
    if not tools:
        return _python()
    for t in tools:
        exe = shutil.which(t)
        if exe:
            return os.path.realpath(exe)
    return None


def missing_tool_message(lang):
    from .hardware import is_android
    if is_android():                   # Termux on a phone: its own packages
        need = {"javascript": "Node.js (pkg install nodejs)", "c": "a C compiler (pkg install clang)",
                "cpp": "a C++ compiler (pkg install clang)"}[lang]
    else:
        need = {"javascript": "Node.js (https://nodejs.org)", "c": "a C compiler (gcc: sudo apt install gcc)",
                "cpp": "a C++ compiler (g++: sudo apt install g++)"}[lang]
    return f"{LANG_NAMES[lang]} needs {need}, which is not installed on this PC."


def guess_language(task):
    """The language a task asks for (\"in JavaScript\", \"C++ function\" ...); Python when none is named."""
    t = " " + task.lower() + " "
    if re.search(r"c\+\+|\bcpp\b", t):
        return "cpp"
    if re.search(r"javascript|node\.?js|\bjs\b", t):
        return "javascript"
    if re.search(r"(\bin|\busing|\bwith|\bfor)\s+c\b(?![#+])|\bc\s+(function|program|code|language)\b|\bansi c\b", t):
        return "c"
    return "python"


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


def _bwrap_cmd(work, timeout, argv=None):
    py = _python()
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
           "--ro-bind", "/usr", "/usr", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    for d in ("/lib", "/lib64", "/bin", "/sbin"):
        if os.path.islink(d):
            cmd += ["--symlink", os.readlink(d), d]
        elif os.path.isdir(d):
            cmd += ["--ro-bind", d, d]
    tools = {os.path.dirname(os.path.dirname(a)) for a in (argv or [])[1:] if os.path.isabs(a)}
    for d in {sys.base_prefix, os.path.dirname(os.path.dirname(py))} | tools:   # Python, node ... outside /usr
        if d and not d.startswith("/usr") and os.path.isdir(d):
            cmd += ["--ro-bind", d, d]
    cmd += ["--bind", work, "/w", "--chdir", "/w", "--setenv", "HOME", "/w"]
    if shutil.which("prlimit"):
        cmd += ["prlimit", f"--as={MEMORY_MB * 2**20}", f"--cpu={timeout}"]
    return cmd + (argv or [py, "-I", "harness.py"])


def _limits():                       # POSIX without a sandbox: memory and CPU limits
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_MB * 2**20,) * 2)
        resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT,) * 2)
    except (ImportError, ValueError, OSError):
        pass


def _files_and_argv(solution, tests, lang):
    """The files to write and the command that runs the tests (inside the work folder)."""
    L = LANGS[lang]
    files = {L["sol"]: solution}
    if lang == "python":
        if not re.search(r"^\s*(from\s+solution\s+import|import\s+solution)", tests, re.M):
            tests = "from solution import *\n" + tests
        files.update({"test_solution.py": tests, "harness.py": HARNESS})
        return files, [_python(), "-I", "harness.py"]
    tool = tool_for(lang)
    files[L["test"]] = tests
    if lang == "javascript":
        # a test() / it() / describe() the AI wrote itself would replace Dofit's and could hide failures
        files[L["test"]] = re.sub(r"\b(function\s+|(?:const|let|var)\s+)(test|it|describe)\b(?=\s*[=(])",
                                  r"\1__own_\2", tests)
        files["harness.js"] = JS_HARNESS
        return files, [tool, "harness.js"]
    if not re.search(r'#\s*include\s*"solution\.', tests):
        files[L["test"]] = f'#include "{L["sol"]}"\n' + tests
    files["driver.py"] = C_DRIVER
    ext = L["sol"].rsplit(".", 1)[1]
    return files, [_python(), "-I", "driver.py", tool, ext, "-std=c17" if lang == "c" else "-std=c++20"]


@contextlib.contextmanager
def _work_dir():
    """A temporary folder, removed afterwards. On Windows a program that just ended (a test
    that crashed on purpose) can hold its files for a moment, and removing them at once failed
    a run (GitHub Actions, 2026-12-29): try again for a few seconds, then leave it to the
    system's temporary-file cleanup rather than fail the check."""
    work = tempfile.mkdtemp(prefix="dofit-code-")
    try:
        yield work
    finally:
        for _ in range(20):
            try:
                shutil.rmtree(work)
                break
            except FileNotFoundError:
                break
            except OSError:
                time.sleep(0.25)
        else:
            shutil.rmtree(work, ignore_errors=True)


def run_tests(solution, tests, ask=None, timeout=TIMEOUT, lang="python"):
    """Run tests against solution. Returns dict(passed, failed: [names], output, sandbox).
    Without a sandbox, ask() must return True first, else Refused is raised."""
    if tool_for(lang) is None:
        raise Refused(missing_tool_message(lang))
    kind = sandbox_kind()
    if kind is None and not (ask and ask()):
        raise Refused("not run: no sandbox on this system and running was not allowed")
    files, argv = _files_and_argv(solution, tests, lang)
    with _work_dir() as work:
        for name, text in files.items():
            with open(os.path.join(work, name), "w", encoding="utf-8") as f:
                f.write(text)
        if kind == "bwrap":
            cmd, opts = _bwrap_cmd(work, timeout, argv), {}
        else:
            cmd = argv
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
        if not out and (p.returncode < 0 or p.returncode > 128):    # killed: CPU time or memory limit
            return dict(passed=0, failed=["timeout"], sandbox=kind,
                        output=f"Stopped: the code ran longer than {timeout} s or used more than {MEMORY_MB} MB "
                               "(endless loop?).")
        summary, body = {"passed": 0, "failed": ["crash"]}, out or "the test run crashed without output"
    if "MemoryError" in body or "Cannot allocate memory" in body:
        body += f"\n(memory limit: {MEMORY_MB} MB)"
    return dict(passed=summary["passed"], failed=summary["failed"], sandbox=kind,
                output=body or "all tests passed")


def code_blocks(text, lang="python"):
    """Code blocks of an answer in this language: blocks marked as another language (```text,
    ```bash ...) are left out, and for Python also unmarked blocks that are not valid Python
    (a table drawn as an example)."""
    out = []
    for mark, body in re.findall(r"```[ \t]*([\w+#-]*)[^\n]*\n(.*?)```", text, re.S):
        if mark.lower() not in LANGS[lang]["fences"]:
            continue
        body = body.strip("\n")
        if lang == "python":
            try:
                compile(body, "<answer>", "exec")
            except (SyntaxError, ValueError):
                if mark == "":           # unmarked and not Python: an example, not code
                    continue
        out.append(body)
    return out


def split_answer(text, lang="python"):
    """(solution, tests) from an answer with two code blocks; tests is None if missing."""
    blocks = [b for b in code_blocks(text, lang) if b.strip()]
    if not blocks:
        return None, None
    tests = [b for b in blocks if re.search(LANGS[lang]["test_line"], b, re.M)]
    rest = [b for b in blocks if b not in tests]
    solution = max(rest, key=len) if rest else (blocks[0] if len(blocks) > 1 else blocks[0])
    return solution, (tests[-1] if tests and tests[-1] is not solution else None)


def _replaces_badly(old, new, lang="python"):
    """New tests that are not valid Python, or keep less than half of the test functions
    (the AI sent only the changed ones), while the old ones are valid."""
    def ok(code):
        if lang != "python":
            return True
        try:
            compile(code, "test_solution.py", "exec")
            return True
        except (SyntaxError, ValueError):
            return False
    return ok(old) and (not ok(new) or count_tests(new, lang) * 2 < count_tests(old, lang))


def count_tests(tests, lang="python"):
    return len(re.findall(LANGS[lang]["count"], tests or "", re.M)) or (1 if "assert" in (tests or "") else 0)


def _prompt(template, task, lang, **kw):
    L = LANGS[lang]
    return template.format(task=task, program_note=L["note"], **kw, **{k: v for k, v in L.items() if k not in kw})


def _pick_candidate(task, chat, n, ask, log, lang="python", stop=lambda: False):
    """n answers (the first like a normal attempt, the others with more variety); every solution
    is run against every answer's tests, and the one passing the most is kept, with the tests it
    passes best. Returns the answer text for attempt 1: the kept code and tests, or the first
    answer as it came when no answer had both blocks. Without a sandbox the question is asked
    once for all these runs. Running out of context on a later answer keeps the earlier ones."""
    if ask is not None:
        said = []

        def ask(_ask=ask):
            if not said:
                said.append(bool(_ask()))
            return said[0]
    from .cloud import is_context_error
    msgs = [{"role": "user", "content": _prompt(PROMPT, task, lang)}]
    cands, first = [], None
    for i in range(n):
        if i and stop():
            break
        log(f"Answer {i + 1} of {n} ...")
        try:
            text = chat(msgs) if i == 0 else chat(msgs, temperature=0.8)
        except Exception as e:
            if i == 0 or not is_context_error(e):
                raise
            break
        if first is None:
            first = text
        s, t = split_answer(text, lang)
        if s and t:
            cands.append((s, t))
    if len(cands) < 2:
        if cands:
            return f"```{LANGS[lang]['fence']}\n{cands[0][0]}\n```\n```{LANGS[lang]['fence']}\n{cands[0][1]}\n```"
        return first
    score = []
    for s, _ in cands:
        rows = []
        for _, t in cands:
            r = run_tests(s, t, ask=ask, lang=lang)
            total = r["passed"] + len(r["failed"])
            rows.append(r["passed"] / total if total else 0)
        score.append(rows)
    best = max(range(len(cands)), key=lambda i: (sum(score[i]), score[i][i]))
    tests = max(range(len(cands)), key=lambda j: (score[best][j], j == best))
    log(f"  Kept answer {best + 1}: it passes {sum(score[best]):.1f} of {len(cands)} answers' tests.")
    fence = LANGS[lang]["fence"]
    return f"```{fence}\n{cands[best][0]}\n```\n```{fence}\n{cands[tests][1]}\n```"


def solve(task, chat, tries=3, user_tests=None, ask=None, log=print, stop=lambda: False,
          candidates=None, lang="python"):
    """The write-test-fix loop. chat(messages) -> answer text. Returns a report dict:
    ok, tries, solution, tests, passed, failed, output, sandbox, tests_by ("you" or "AI"), note.
    candidates (default ANSWERS) > 1: the first attempt is the best of that many answers, checked against each
    other's tests (fewer wrong PASSED results; see results/test-and-fix-ideas-2026-12-21.md).
    lang: python, javascript, c or cpp (see LANGS)."""
    L = LANGS[lang]
    if tool_for(lang) is None:
        raise Refused(missing_tool_message(lang))
    messages = [{"role": "user", "content": _prompt(PROMPT_USER_TESTS, task, lang, tests=user_tests)
                 if user_tests else _prompt(PROMPT, task, lang)}]
    what = "the solution in one code block" if user_tests else "both code blocks"
    rep = dict(ok=False, tries=0, solution=None, tests=user_tests, passed=0, failed=[], output="",
               sandbox=sandbox_kind(), tests_by="you" if user_tests else "AI", note="", lang=lang)
    first_count = None
    given = None                       # attempt 1 answer picked from several answers
    candidates = ANSWERS if candidates is None else candidates
    if not user_tests and candidates > 1:
        try:
            given = _pick_candidate(task, chat, candidates, ask, log, lang, stop)
        except Exception as e:
            from .cloud import is_context_error
            if not is_context_error(e):
                raise
            log("  Stopped: " + NO_ROOM + ".")
            rep["note"], rep["tries"] = NO_ROOM, 1
            return rep
    for attempt in range(1, tries + 1):
        if stop():
            rep["note"] = "stopped"
            break
        log(f"Attempt {attempt}: asking the AI ..." if not (given is not None and attempt == 1)
            else "Attempt 1: the kept answer")
        try:
            answer = given if given is not None and attempt == 1 else chat(messages)
        except Exception as e:
            from .cloud import is_context_error
            if not is_context_error(e):
                raise
            log("  Stopped: " + NO_ROOM + ".")
            rep["note"], rep["tries"] = NO_ROOM, attempt
            break
        solution, tests = split_answer(answer, lang)
        if user_tests:
            tests = user_tests
            if solution is None:
                blocks = code_blocks(answer, lang)
                solution = max(blocks, key=len) if blocks else None
        elif tests is None and rep["tests"]:
            tests = rep["tests"]                       # the AI only resent the solution
        elif rep["tests"] and tests and _replaces_badly(rep["tests"], tests, lang):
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
        n = count_tests(tests, lang)
        if first_count is None:
            first_count = n
        r = run_tests(solution, tests, ask=ask, lang=lang)
        rep.update(passed=r["passed"], failed=r["failed"], output=r["output"], sandbox=r["sandbox"])
        if not r["failed"]:
            rep["ok"] = True
            log(f"  {r['passed']} of {r['passed']} tests passed.")
            if not user_tests and n < max(3, first_count):
                rep["note"] = (f"only {n} test function(s)" if n < 3 else
                               f"the AI removed tests while fixing ({first_count} -> {n})")
            break
        log(f"  {r['passed']} passed, {len(r['failed'])} failed: {', '.join(r['failed'][:5])}")
        f, c = L["fence"], L["comment"]
        code = (f"```{f}\n{c} {L['sol']}\n{solution}\n```\n"
                + ("" if user_tests else f"```{f}\n{c} {L['test']}\n{tests}\n```\n"))
        messages = [{"role": "user", "content": FIX.format(task_part=messages[0]["content"] + "\n\n", code=code,
                                                            output=r["output"][-OUTPUT_TAIL:], what=what)}]
    return rep


def chat_function(kind, base, key, model, system="", stop=None, think=False, temperature=0):
    """chat(messages) -> text, through the same connection code as the chat window.
    On a local server thinking is switched off (think=False): measured on 35 tasks with Qwen3.6,
    Test & fix without thinking got 32 right at ~48 s per task, while thinking took minutes per
    attempt and filled an 8k context before any code was written. chat.no_room is True after an
    answer that was only thinking."""
    from . import cloud
    def chat(messages, temperature=temperature):
        # local servers only: thinking off, and the temperature all measurements used (0)
        extra = {"chat_template_kwargs": {"enable_thinking": bool(think)}, "temperature": temperature}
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
    ap.add_argument("--lang", choices=["auto", *LANGS], default="auto",
                    help="language: python, javascript, c or cpp (default: the one the task names, else Python)")
    ap.add_argument("--answers", type=int, default=ANSWERS,
                    help="answers compared for the first attempt (default %(default)s; 1 is about twice as "
                         "fast but more often says PASSED for wrong code)")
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
    lang = guess_language(task) if a.lang == "auto" else a.lang
    if a.lang == "auto" and a.tests:
        lang = {".js": "javascript", ".mjs": "javascript", ".c": "c", ".cpp": "cpp", ".cc": "cpp"}.get(
            os.path.splitext(a.tests)[1].lower(), lang)
    if tool_for(lang) is None:
        sys.exit(missing_tool_message(lang))
    if lang != "python":
        print(f"Language: {LANG_NAMES[lang]}")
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
        rep = solve(task, chat, tries=a.tries, user_tests=user_tests, ask=ask, candidates=a.answers, log=lambda m: print(m), lang=lang)
    except Refused as e:
        sys.exit(str(e))
    except OSError as e:
        sys.exit(f"Could not reach the AI at {a.server}: {e}. Start one with `dofit run MODEL`, or use --server.")
    L = LANGS[lang]
    if rep["solution"]:
        print(f"\n{L['comment']} {L['sol']}\n" + rep["solution"])
    if rep["tests"] and rep["tests_by"] == "AI":
        print(f"\n{L['comment']} {L['test']}\n" + rep["tests"])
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
