import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest import mock

from dofit import ollama, setup


def fake_apps(jan=None, oll=None, lms=None):
    def ret(v):
        return lambda hw, ctx: v if v is not None else (None, "not installed")
    return [mock.patch.object(setup, "jan_changes", side_effect=ret(jan)),
            mock.patch.object(setup, "ollama_changes", side_effect=ret(oll)),
            mock.patch.object(setup, "lmstudio_changes", side_effect=ret(lms)),
            mock.patch("dofit.cli.app_header", return_value=mock.Mock(gpus=[]))]


def run(args, apps, answer=None):
    out = StringIO()
    for p in apps:
        p.start()
    try:
        with mock.patch("sys.stdin") as stdin, mock.patch("builtins.input", return_value=answer or ""), \
                redirect_stdout(out):
            stdin.isatty.return_value = answer is not None
            code = setup.main(args)
    finally:
        for p in apps:
            p.stop()
    return code, out.getvalue()


class Setup(unittest.TestCase):
    def changes(self):
        self.applied = []
        ok = setup.Change("Jan", "m1", "context 32768", lambda: self.applied.append("m1"))
        same = setup.Change("Jan", "m2", "context 8192", lambda: self.applied.append("m2"), done=True)
        return [ok, same], "/data"

    def test_default_answer_is_no(self):
        code, out = run([], fake_apps(jan=self.changes()), answer="")
        self.assertEqual(self.applied, [])
        self.assertIn("Nothing changed", out)

    def test_yes_applies_only_what_changes(self):
        code, out = run(["--yes"], fake_apps(jan=self.changes()))
        self.assertEqual((code, self.applied), (0, ["m1"]))
        self.assertIn("[already set] m2", out)
        self.assertIn("Jan: restart it", out)

    def test_one_failure_does_not_stop_the_rest(self):
        def boom():
            raise OSError("refused")
        bad = setup.Change("LM Studio", "x", "s", boom)
        code, out = run(["--yes"], fake_apps(jan=self.changes(), lms=([bad], "/home")))
        self.assertEqual((code, self.applied), (1, ["m1"]))
        self.assertIn("FAILED: LM Studio x: refused", out)

    def test_without_a_terminal_it_asks_for_yes(self):
        code, out = run([], fake_apps(jan=self.changes()))
        self.assertEqual(self.applied, [])
        self.assertIn("dofit setup --yes", out)

    def test_no_apps(self):
        code, out = run([], fake_apps())
        self.assertEqual(code, 0)
        self.assertIn("None of Jan, Ollama or LM Studio was found", out)

    def test_ollama_copy_names(self):
        self.assertTrue(ollama.is_copy("qwen36-iq4:dofit"))
        self.assertTrue(ollama.is_copy("qwen3:8b-dofit"))
        self.assertFalse(ollama.is_copy("qwen3:8b"))


if __name__ == "__main__":
    unittest.main()
