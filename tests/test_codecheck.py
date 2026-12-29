import os
import shutil
import tempfile
import unittest
from unittest import mock

from dofit import codecheck as cc

GOOD = "def add(a, b):\n    return a + b\n"
BAD = "def add(a, b):\n    return a - b\n"
TESTS = ("from solution import *\n\ndef test_small():\n    assert add(1, 2) == 3\n\n"
         "def test_zero():\n    assert add(0, 0) == 0\n\ndef test_negative():\n    assert add(-1, 1) == 0\n")


def answer(solution, tests=TESTS):
    return f"Here you go.\n```python\n{solution}```\nAnd the tests:\n```python\n{tests}```\n"


def setUpModule():
    # the loop tests below give one answer per attempt; Ideas tests the default of 3 answers
    global _answers
    _answers, cc.ANSWERS = cc.ANSWERS, 1


def tearDownModule():
    cc.ANSWERS = _answers


def fake_chat(replies):
    seen = []

    def chat(messages):
        seen.append([m["content"] for m in messages])
        return replies.pop(0)
    chat.seen = seen
    return chat



class WorkDir(unittest.TestCase):
    def test_a_folder_held_for_a_moment_is_removed_without_failing(self):
        """Windows: a program that just crashed can hold its folder briefly (CI, 2026-12-29)."""
        real, calls = cc.shutil.rmtree, []

        def held(path, ignore_errors=False):
            calls.append(path)
            if len(calls) < 3 and not ignore_errors:
                raise PermissionError(32, "being used by another process")
            real(path, ignore_errors=ignore_errors)
        with mock.patch.object(cc.shutil, "rmtree", held), \
                mock.patch.object(cc.time, "sleep", lambda s: None):
            with cc._work_dir() as work:
                open(os.path.join(work, "t.exe"), "w").close()
        self.assertEqual(len(calls), 3)
        self.assertFalse(os.path.exists(work))

    def test_a_folder_that_stays_held_does_not_fail_the_run(self):
        def held(path, ignore_errors=False):
            if not ignore_errors:
                raise PermissionError(5, "Access is denied")
        with mock.patch.object(cc.shutil, "rmtree", held), \
                mock.patch.object(cc.time, "sleep", lambda s: None):
            with cc._work_dir() as work:
                pass
        shutil.rmtree(work, ignore_errors=True)

class Split(unittest.TestCase):
    def test_two_blocks(self):
        s, t = cc.split_answer(answer(GOOD))
        self.assertEqual(s.strip(), GOOD.strip())
        self.assertIn("def test_small", t)

    def test_tests_first_and_no_language(self):
        s, t = cc.split_answer(f"```\n{TESTS}```\n```py\n{GOOD}```")
        self.assertIn("return a + b", s)
        self.assertIn("test_zero", t)

    def test_only_solution(self):
        s, t = cc.split_answer(f"```python\n{GOOD}```")
        self.assertIn("return a + b", s)
        self.assertIsNone(t)

    def test_example_blocks_are_not_the_solution(self):
        text = (f"```python\n{GOOD}```\nIt prints:\n```\nName | Age\n-----+---\n```\n"
                f"```text\nsome output that is long enough to be the longest block of all\n```\n```python\n{TESTS}```")
        s, t = cc.split_answer(text)
        self.assertIn("return a + b", s)
        self.assertIn("test_zero", t)

    def test_count(self):
        self.assertEqual(cc.count_tests(TESTS), 3)
        self.assertEqual(cc.count_tests("assert 1 == 1"), 1)
        self.assertEqual(cc.count_tests(""), 0)


class Run(unittest.TestCase):
    """Runs real code: in the sandbox where there is one, else after ask()."""
    def run_tests(self, sol, tests=TESTS, **kw):
        return cc.run_tests(sol, tests, ask=lambda: True, **kw)

    def test_pass_and_fail(self):
        r = self.run_tests(GOOD)
        self.assertEqual((r["passed"], r["failed"]), (3, []))
        r = self.run_tests(BAD)
        self.assertEqual(r["passed"], 1)                    # add(0, 0) is still 0
        self.assertEqual(sorted(r["failed"]), ["test_negative", "test_small"])
        self.assertIn("FAILED test_small", r["output"])

    def test_broken_solution(self):
        r = self.run_tests("def add(a, b)\n    return a + b\n")
        self.assertEqual(r["failed"], ["loading the modules"])
        self.assertIn("SyntaxError", r["output"])

    def test_tests_without_import_line(self):
        r = self.run_tests(GOOD, "assert add(2, 2) == 4\n")
        self.assertEqual((r["passed"], r["failed"]), (1, []))

    def test_unittest_classes_run(self):
        # tests written as a unittest.TestCase used to be skipped, and the run said PASSED
        tests = ("import unittest\nfrom solution import *\n\nclass TestAdd(unittest.TestCase):\n"
                 "    def test_small(self):\n        self.assertEqual(add(1, 2), 3)\n\n"
                 "    def test_zero(self):\n        self.assertEqual(add(0, 0), 0)\n\n"
                 "    def test_negative(self):\n        self.assertEqual(add(-1, 1), 0)\n")
        r = self.run_tests(GOOD, tests)
        self.assertEqual((r["passed"], r["failed"]), (3, []), r["output"])
        r = self.run_tests(BAD, tests)
        self.assertEqual(r["passed"], 1)
        self.assertEqual(sorted(r["failed"]), ["TestAdd.test_negative", "TestAdd.test_small"])
        self.assertIn("FAILED TestAdd.test_small", r["output"])
        self.assertNotIn("dofit-code-", r["output"])          # no temporary folder names for the AI

    def test_plain_test_classes_run(self):
        tests = ("from solution import *\n\nclass TestAdd:\n    def setup_method(self, method):\n"
                 "        self.one = 1\n\n    def test_small(self):\n        assert add(self.one, 2) == 3\n\n"
                 "    def test_negative(self):\n        assert add(-1, self.one) == 0\n")
        self.assertEqual(self.run_tests(GOOD, tests)["passed"], 2)
        r = self.run_tests(BAD, tests)
        self.assertEqual(sorted(r["failed"]), ["TestAdd.test_negative", "TestAdd.test_small"])

    def test_a_class_without_tests_is_not_a_pass(self):
        r = self.run_tests(GOOD, "import unittest\nfrom unittest import TestCase\n\n"
                                 "class TestAdd(unittest.TestCase):\n    pass\n")
        self.assertEqual((r["passed"], r["failed"]), (0, ["no tests"]))

    def test_sys_exit_fails_only_that_test(self):
        tests = TESTS.replace("def test_zero():\n    assert add(0, 0) == 0\n",
                              "def test_zero():\n    import sys\n    sys.exit(0)\n")
        r = self.run_tests(GOOD, tests)
        self.assertEqual((r["passed"], r["failed"]), (2, ["test_zero"]), r["output"])
        self.assertIn("sys.exit", r["output"])
        r = self.run_tests(GOOD, "import unittest\nfrom solution import *\n\nclass TestAdd(unittest.TestCase):\n"
                                 "    def test_exit(self):\n        raise SystemExit(1)\n\n"
                                 "    def test_small(self):\n        self.assertEqual(add(1, 2), 3)\n")
        self.assertEqual((r["passed"], r["failed"]), (1, ["TestAdd.test_exit"]))

    def test_async_tests_are_awaited(self):
        r = self.run_tests(BAD, "from solution import *\n\nasync def test_small():\n    assert add(1, 2) == 3\n")
        self.assertEqual(r["failed"], ["test_small"])

    def test_endless_loop_is_stopped(self):
        r = self.run_tests("def add(a, b):\n    while True: pass\n", timeout=2)
        self.assertTrue(r["failed"])

    @unittest.skipUnless(cc.sandbox_kind() == "bwrap", "needs the Linux sandbox")
    def test_sandbox_blocks_network_and_home(self):
        secret = os.path.join(os.path.expanduser("~"), ".dofit-sandbox-probe")
        with open(secret, "w") as f:
            f.write("x")
        self.addCleanup(os.remove, secret)
        probe = (f"import socket, os\n"
                 f"def test_no_network():\n"
                 f"    try:\n        socket.create_connection(('1.1.1.1', 53), timeout=3)\n        assert False, 'network'\n"
                 f"    except OSError: pass\n"
                 f"def test_no_home():\n    assert not os.path.exists({secret!r})\n")
        r = self.run_tests(GOOD, probe)
        self.assertEqual(r["failed"], [], r["output"])
        self.assertEqual(r["sandbox"], "bwrap")

    def test_without_sandbox_asks_first(self):
        with mock.patch.dict(cc._SANDBOX, {"kind": None}):
            with self.assertRaises(cc.Refused):
                cc.run_tests(GOOD, TESTS, ask=lambda: False)
            r = cc.run_tests(GOOD, TESTS, ask=lambda: True)
            self.assertEqual((r["passed"], r["sandbox"]), (3, None))


class Loop(unittest.TestCase):
    def solve(self, replies, **kw):
        chat = fake_chat(list(replies))
        rep = cc.solve("add two numbers", chat, ask=lambda: True, log=lambda *a: None, **kw)
        return rep, chat

    def test_fixed_on_second_try(self):
        rep, chat = self.solve([answer(BAD), answer(GOOD)])
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["tries"], 2)
        self.assertIn("FAILED test_small", chat.seen[1][0])      # the failure went back to the AI
        self.assertIn("return a + b", rep["solution"])

    def test_retry_is_one_short_message(self):
        rep, chat = self.solve([answer(BAD), answer(BAD), answer(GOOD)])
        self.assertTrue(rep["ok"])
        for seen in chat.seen[1:]:
            self.assertEqual(len(seen), 1)                     # not the growing conversation
            self.assertIn("add two numbers", seen[0])          # the task
            self.assertIn("return a - b", seen[0])             # the last code
            self.assertIn("A test can be wrong too", seen[0])

    def test_answer_that_was_only_thinking(self):
        replies = ["", answer(GOOD)]

        def chat(messages):
            chat.no_room = True
            return replies.pop(0)
        rep = cc.solve("add", chat, ask=lambda: True, log=lambda *a: None)
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["tries"], 1)                      # stops: retrying cannot help
        self.assertIn("larger context", cc.report_text(rep))

    def test_thinking_off_only_for_local_servers(self):
        from dofit import cloud
        sent = []

        class Resp(list):
            def close(self): pass

        def fake_request(url, body, headers):
            sent.append(body)
            return Resp([b'data: {"choices":[{"delta":{"content":"ok"}}]}\n', b"data: [DONE]\n"])
        with mock.patch.object(cloud, "_request", fake_request):
            cc.chat_function("openai", "http://127.0.0.1:8081/v1", "", "local")([{"role": "user", "content": "x"}])
            cc.chat_function("openai", "https://api.openai.com/v1", "k", "gpt-5")([{"role": "user", "content": "x"}])
        self.assertEqual(sent[0]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("chat_template_kwargs", sent[1])

    def test_broken_or_partial_new_tests_keep_the_old_ones(self):
        partial = "    def test_small():\n        assert add(1, 2) == 3\n"          # indented fragment
        one = "from solution import *\ndef test_small():\n    assert add(1, 2) == 3\n"
        for new in (partial, one):
            rep, chat = self.solve([answer(BAD), answer(GOOD, new)])
            self.assertTrue(rep["ok"], new)
            self.assertEqual(rep["tests"].strip(), TESTS.strip())
            self.assertEqual(rep["passed"], 3)

    def test_gives_up(self):
        rep, _ = self.solve([answer(BAD)] * 3, tries=3)
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["tries"], 3)
        self.assertIn("NOT PASSED", cc.report_text(rep))

    def test_user_tests_cannot_be_changed_by_the_ai(self):
        weak = "from solution import *\ndef test_x():\n    assert True\n"
        rep, chat = self.solve([answer(BAD, weak), f"```python\n{GOOD}```"], user_tests=TESTS)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["tests"], TESTS)
        self.assertEqual(rep["tests_by"], "you")
        self.assertIn("def test_negative", chat.seen[0][0])       # the AI saw the user's tests

    def test_missing_tests_block_is_asked_again(self):
        rep, chat = self.solve([f"```python\n{GOOD}```", answer(GOOD)])
        self.assertTrue(rep["ok"])
        self.assertIn("did not contain the tests", chat.seen[1][-1])

    def test_weak_tests_are_reported(self):
        one = "from solution import *\ndef test_a():\n    assert add(1, 1) == 2\n"
        rep, _ = self.solve([answer(GOOD, one)])
        self.assertTrue(rep["ok"])
        self.assertIn("only 1 test", rep["note"])
        self.assertIn("weaker", cc.report_text(rep))

    def test_removed_tests_are_reported(self):
        rep, _ = self.solve([answer(BAD, TESTS + "def test_d():\n    assert add(5, 5) == 10\n"), answer(GOOD)])
        self.assertIn("removed tests", rep["note"])

    def test_stop(self):
        rep, _ = self.solve([answer(GOOD)], stop=lambda: True)
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["note"], "stopped")


class Cli(unittest.TestCase):
    def test_saves_only_when_passing(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        out = os.path.join(d.name, "sol.py")
        with mock.patch.object(cc, "chat_function", return_value=fake_chat([answer(GOOD)])), \
                mock.patch("builtins.print"):
            self.assertEqual(cc.main(["add numbers", "--out", out, "--yes"]), 0)
        with open(out) as f:
            self.assertIn("return a + b", f.read())
        out2 = out + "2"
        with mock.patch.object(cc, "chat_function", return_value=fake_chat([answer(BAD)])), \
                mock.patch("builtins.print"):
            self.assertEqual(cc.main(["add numbers", "--out", out2, "--yes", "--tries", "1"]), 1)
        self.assertFalse(os.path.exists(out2))


if __name__ == "__main__":
    unittest.main()


JS_GOOD = "function add(a, b) { return a + b; }\nmodule.exports = { add };\n"
JS_BAD = JS_GOOD.replace("a + b", "a - b")
JS_TESTS = ("const assert = require('assert');\nconst { add } = require('./solution');\n"
            "test('small', () => { assert.strictEqual(add(1, 2), 3); });\n"
            "test('zero', () => { assert.strictEqual(add(0, 0), 0); });\n"
            "test('negative', () => { assert.strictEqual(add(-1, 1), 0); });\n")
C_GOOD = "int add(int a, int b) { return a + b; }\n"
C_BAD = C_GOOD.replace("a + b", "a - b")
C_TESTS = ('#include "solution.c"\n#include <assert.h>\nvoid test_small(void) { assert(add(1, 2) == 3); }\n'
           "void test_zero(void) { assert(add(0, 0) == 0); }\nvoid test_negative(void) { assert(add(-1, 1) == 0); }\n")


class Languages(unittest.TestCase):
    def test_guess(self):
        for task, lang in [("a C++ class for a stack", "cpp"), ("write it in JavaScript", "javascript"),
                           ("use node.js", "javascript"), ("a function in C that reverses", "c"),
                           ("make a C program", "c"), ("parse CSV lines", "python"), ("C# is not supported", "python")]:
            self.assertEqual(cc.guess_language(task), lang, task)

    def test_split_and_count(self):
        s, t = cc.split_answer(f"```javascript\n{JS_GOOD}```\n```js\n{JS_TESTS}```", "javascript")
        self.assertIn("a + b", s)
        self.assertEqual(cc.count_tests(t, "javascript"), 3)
        s, t = cc.split_answer(f"```c\n{C_GOOD}```\n```c\n{C_TESTS}```\n```bash\ngcc x.c\n```", "c")
        self.assertIn("a + b", s)
        self.assertEqual(cc.count_tests(t, "c"), 3)

    def run_lang(self, lang, good, bad, tests):
        if cc.tool_for(lang) is None:
            self.skipTest(f"{lang} is not installed")
        r = cc.run_tests(good, tests, ask=lambda: True, lang=lang)
        self.assertEqual((r["passed"], r["failed"]), (3, []), r["output"])
        r = cc.run_tests(bad, tests, ask=lambda: True, lang=lang)
        self.assertEqual(r["passed"], 1)
        self.assertEqual(len(r["failed"]), 2, r["output"])
        return r

    def test_javascript(self):
        r = self.run_lang("javascript", JS_GOOD, JS_BAD, JS_TESTS)
        self.assertIn("FAILED small", r["output"])
        esm = "export function add(a, b) { return a + b; }\n"            # the newer module style works too
        self.assertEqual(cc.run_tests(esm, JS_TESTS, ask=lambda: True, lang="javascript")["passed"], 3)

    def test_c(self):
        r = self.run_lang("c", C_GOOD, C_BAD, C_TESTS)
        self.assertIn("Assertion", r["output"])
        r = cc.run_tests("int add(int a, int b) { return a + b }\n", C_TESTS, ask=lambda: True, lang="c")
        self.assertEqual(r["failed"], ["compiling"])
        crash = "int add(int a, int b) { int *p = 0; return *p + a + b; }\n"
        r = cc.run_tests(crash, C_TESTS, ask=lambda: True, lang="c")
        self.assertEqual(r["passed"], 0)
        self.assertIn("null", r["output"])         # UBSan's "null pointer", or the crash message

    def test_cpp(self):
        self.run_lang("cpp", C_GOOD, C_BAD, C_TESTS.replace("solution.c", "solution.cpp"))

    def test_own_test_function_cannot_hide_failures(self):
        if cc.tool_for("javascript") is None:
            self.skipTest("node is not installed")
        own = JS_TESTS + ("function test(name, fn) {\n  try { fn(); console.log('ok ' + name); }\n"
                          "  catch (e) { console.log('x ' + name); }\n}\n")
        r = cc.run_tests(JS_BAD, own, ask=lambda: True, lang="javascript")
        self.assertEqual((r["passed"], len(r["failed"])), (1, 2), r["output"])

    def test_endless_loop_says_so(self):
        if cc.tool_for("javascript") is None:
            self.skipTest("node is not installed")
        r = cc.run_tests("function add(){ while (true) {} }\nmodule.exports = { add };", JS_TESTS,
                         ask=lambda: True, lang="javascript", timeout=3)
        self.assertEqual(r["failed"], ["timeout"])

    def test_missing_tool(self):
        with mock.patch.object(cc, "tool_for", return_value=None):
            with self.assertRaises(cc.Refused) as e:
                cc.solve("add in JavaScript", fake_chat([]), lang="javascript")
        self.assertIn("Node.js", str(e.exception))

    def test_loop_in_javascript(self):
        if cc.tool_for("javascript") is None:
            self.skipTest("node is not installed")
        chat = fake_chat([f"```javascript\n{JS_BAD}```\n```javascript\n{JS_TESTS}```",
                          f"```javascript\n{JS_GOOD}```"])
        rep = cc.solve("add two numbers", chat, ask=lambda: True, log=lambda *a: None, lang="javascript")
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["tries"], 2)
        self.assertIn("```javascript\n// solution.js", chat.seen[1][0])
        self.assertIn("JavaScript (Node.js)", chat.seen[0][0])


class Ideas(unittest.TestCase):
    def test_several_answers_keeps_the_one_most_tests_agree_with(self):
        weak = "from solution import *\ndef test_a():\n    assert add(0, 0) == 0\n"
        replies = [answer(BAD, weak), answer(GOOD), answer(GOOD)]

        def chat(messages, temperature=0):
            return replies.pop(0)
        rep = cc.solve("add", chat, ask=lambda: True, log=lambda *a: None, candidates=3)
        self.assertTrue(rep["ok"])
        self.assertIn("a + b", rep["solution"])
        self.assertEqual(rep["tries"], 1)


class Answers(unittest.TestCase):
    def test_default_is_three(self):
        self.assertEqual(_answers, 3)

    def test_default_compares_three_answers(self):
        weak = "from solution import *\ndef test_a():\n    assert add(0, 0) == 0\n"
        replies = [answer(BAD, weak), answer(GOOD), answer(GOOD)]
        temps = []

        def chat(messages, temperature=0):
            temps.append(temperature)
            return replies.pop(0)
        with mock.patch.object(cc, "ANSWERS", 3):
            rep = cc.solve("add", chat, ask=lambda: True, log=lambda *a: None)
        self.assertTrue(rep["ok"])
        self.assertIn("a + b", rep["solution"])
        self.assertEqual(temps, [0, 0.8, 0.8])

    def test_no_sandbox_asks_once_for_all_runs(self):
        asked = []
        replies = [answer(GOOD), answer(GOOD), answer(GOOD)]

        def chat(messages, temperature=0):
            return replies.pop(0)

        def ask():
            asked.append(1)
            return True
        with mock.patch.object(cc, "sandbox_kind", return_value=None), \
             mock.patch.object(cc, "_bwrap_cmd", side_effect=AssertionError("no sandbox")):
            rep = cc.solve("add", chat, ask=ask, log=lambda *a: None, candidates=3)
        self.assertTrue(rep["ok"])
        self.assertEqual(len(asked), 2)          # once for the 9 comparison runs, once for attempt 1

    def test_full_context_on_a_later_answer_keeps_the_first(self):
        from dofit import cloud
        replies = [answer(GOOD)]

        def chat(messages, temperature=0):
            if replies:
                return replies.pop(0)
            raise cloud.CloudError("the request exceeds the available context size")
        rep = cc.solve("add", chat, ask=lambda: True, log=lambda *a: None, candidates=3)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["tries"], 1)

    def test_first_answer_without_tests_is_still_used(self):
        replies = [f"```python\n{GOOD}```", f"```python\n{GOOD}```", f"```python\n{GOOD}```", answer(GOOD)]
        seen = []

        def chat(messages, temperature=0):
            seen.append(messages[-1]["content"])
            return replies.pop(0)
        rep = cc.solve("add", chat, ask=lambda: True, log=lambda *a: None, candidates=3)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["tries"], 2)
        self.assertIn("did not contain the tests", seen[-1])

    def test_cli_answers_option(self):
        with mock.patch.object(cc, "solve", return_value=dict(ok=True, tries=1, solution="x", tests="t",
                                                            tests_by="AI", output="", passed=3, failed=[],
                                                            sandbox="bwrap", note="", lang="python")) as m, \
             mock.patch("sys.stdout"):
            cc.main(["add two numbers", "--answers", "1"])
        self.assertEqual(m.call_args.kwargs["candidates"], 1)
