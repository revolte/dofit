"""Termux fixes: loading figure never above the model size, short progress lines on narrow
terminals, and recommend on a phone checks only small models."""
import io
import unittest
from contextlib import redirect_stdout
from unittest import mock

from dofit import hf, recommend
from dofit.run import load_line


class LoadLine(unittest.TestCase):
    def test_never_more_than_the_model(self):
        # seen in Termux: "99% (0.7 of 0.6 GB)" (the libraries' bytes counted too)
        line = load_line(0.7e9, 0.64e9, 14)
        self.assertIn("(0.6 of 0.6 GB)", line)
        self.assertIn("99%", line)

    def test_short(self):
        self.assertEqual(load_line(0.32e9, 0.64e9, 5, short=True), " loading 50%, 5 s")
        self.assertEqual(load_line(None, 0, 7, short=True), " loading ... 7 s")


class FitLine(unittest.TestCase):
    def test_pipe_keeps_the_full_line(self):
        # the window reads `dofit run` through a pipe and parses the full lines
        self.assertIsNone(hf.term_width(io.StringIO()))
        self.assertEqual(hf.fit_line(io.StringIO(), "long line", "short"), "long line")

    def test_narrow_terminal_gets_the_short_line(self):
        full = "  downloading 0.40 / 0.64 GB (62%), 23 MB/s, 0m10s left   "
        with mock.patch.object(hf, "term_width", return_value=44):
            self.assertEqual(hf.fit_line(None, full, "short"), "short")
        with mock.patch.object(hf, "term_width", return_value=120):
            self.assertEqual(hf.fit_line(None, full, "short"), full)


class PhoneRecommend(unittest.TestCase):
    def run_main(self, argv):
        seen = []

        def evaluate(repo, *args, **kw):
            seen.append(repo)
            return {"repo": repo, "error": "not checked in this test"}
        out = io.StringIO()
        with mock.patch.object(recommend, "evaluate_repo", evaluate), redirect_stdout(out):
            recommend.main(argv)
        return seen, out.getvalue()

    def test_phone_checks_only_small_models(self):
        with mock.patch.object(hf, "search_repos", side_effect=AssertionError("searched")):
            seen, out = self.run_main(["--ram", "8", "--phone"])
        self.assertEqual(sorted(seen), sorted(recommend.PHONE_MODELS))
        self.assertIn("small models only", out)

    def test_phone_with_search_still_searches(self):
        with mock.patch.object(hf, "search_repos", return_value=["someone/Big-70B-GGUF"]) as s:
            seen, _ = self.run_main(["--ram", "8", "--phone", "--search", "qwen3"])
        s.assert_called_once()
        self.assertIn("someone/Big-70B-GGUF", seen)
        self.assertIn("Qwen/Qwen3-0.6B-GGUF", seen)

    def test_computer_unchanged(self):
        with mock.patch.object(hf, "search_repos", return_value=["a/B-GGUF"]) as s:
            seen, _ = self.run_main(["--ram", "16"])
        s.assert_called_once()
        self.assertNotIn("Qwen/Qwen3-0.6B-GGUF", seen)   # phone-only additions


if __name__ == "__main__":
    unittest.main()
