import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest import mock

from dofit import jan, lmstudio, ollama


def run(main, args):
    out = StringIO()
    module = __import__(main.__module__, fromlist=["x"])
    with mock.patch.object(module, "app_header") as header, redirect_stdout(out):
        code = main(args)
    return code, out.getvalue(), header.called


class Status(unittest.TestCase):
    def test_not_installed_is_a_plain_message_after_the_machine_summary(self):
        code, out, header = run(jan.main, ["--jan-data", "/nonexistent"])
        self.assertEqual((code, header), (0, True))
        self.assertIn("Jan: not installed", out)
        code, out, header = run(lmstudio.main, ["--lmstudio-home", "/nonexistent"])
        self.assertEqual((code, header), (0, True))
        self.assertIn("LM Studio: not installed", out)

    def test_installed_without_models(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "llamacpp"))
            code, out, _ = run(jan.main, ["--jan-data", d])
        self.assertEqual(code, 0)
        self.assertIn("Jan: installed", out)
        self.assertIn("no llama.cpp chat models yet", out)

    def test_ollama_installed_check(self):
        with mock.patch("shutil.which", return_value=None), \
                mock.patch("dofit.cli.OLLAMA_DIRS", ["/nonexistent"]):
            self.assertFalse(ollama.installed())
        with tempfile.TemporaryDirectory() as d, mock.patch("shutil.which", return_value=None), \
                mock.patch("dofit.cli.OLLAMA_DIRS", [d]):
            self.assertTrue(ollama.installed())


if __name__ == "__main__":
    unittest.main()
