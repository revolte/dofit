"""A split model with parts missing gives a clear message, not a traceback."""
import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from dofit import cli
from dofit.gguf_reader import MissingPartError, missing_parts, read_gguf


class MissingParts(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.part2 = os.path.join(self.dir, "M-BF16-00002-of-00003.gguf")
        open(self.part2, "wb").close()

    def test_missing_listed(self):
        self.assertEqual([os.path.basename(p) for p in missing_parts(self.part2)],
                         ["M-BF16-00001-of-00003.gguf", "M-BF16-00003-of-00003.gguf"])
        single = os.path.join(self.dir, "single.gguf")
        open(single, "wb").close()
        self.assertEqual(missing_parts(single), [])
        with self.assertRaises(MissingPartError) as e:
            read_gguf(self.part2)
        self.assertIn("split in 3 files", str(e.exception))

    def test_cli_message(self):
        err = io.StringIO()
        with redirect_stderr(err), redirect_stdout(io.StringIO()):
            code = cli.main(["plan", self.part2])
        self.assertEqual(code, 1)
        self.assertIn("M-BF16-00001-of-00003.gguf", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())


if __name__ == "__main__":
    unittest.main()
