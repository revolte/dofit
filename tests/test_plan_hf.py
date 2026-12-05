import io
import unittest
import urllib.error
from contextlib import redirect_stdout
from unittest import mock

from dofit import cli, hf
from tests.helpers import load_profile, test_machine


class PlanHf(unittest.TestCase):
    def test_plan_reads_hf_header_only(self):
        variant = mock.Mock(repo="Qwen/Qwen3-4B-GGUF", quant="Q4_K_M")
        p = load_profile("qwen3-4b")
        with mock.patch.object(hf, "find_variant", return_value=variant) as fv, \
                mock.patch.object(hf, "fetch_profile", return_value=(p, 0)), \
                mock.patch.object(cli.hardware, "detect", return_value=test_machine()), \
                mock.patch.object(cli.planner, "load_calibration"):
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli.main(["plan", "hf:Qwen/Qwen3-4B-GGUF"]), 0)
        fv.assert_called_once_with("Qwen/Qwen3-4B-GGUF")
        self.assertIn("dofit run hf:Qwen/Qwen3-4B-GGUF:Q4_K_M", out.getvalue())
        self.assertNotIn("llama-server -m", out.getvalue())

    def test_unknown_repo_is_a_plain_error(self):
        err = urllib.error.HTTPError("u", 401, "Unauthorized", {}, None)
        self.addCleanup(err.close)
        with mock.patch.object(hf, "list_variants", side_effect=err):
            with self.assertRaisesRegex(ValueError, "no model nobody/none on Hugging Face"):
                hf.find_variant("nobody/none")


if __name__ == "__main__":
    unittest.main()
