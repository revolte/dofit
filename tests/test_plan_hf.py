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
        # a body to close: Python 3.9 cannot close an HTTPError without one
        err = urllib.error.HTTPError("u", 401, "Unauthorized", {}, io.BytesIO())
        self.addCleanup(err.close)
        with mock.patch.object(hf, "list_variants", side_effect=err):
            with self.assertRaisesRegex(ValueError, "no model nobody/none on Hugging Face"):
                hf.find_variant("nobody/none")


class Search(unittest.TestCase):
    MODELS = [{"id": "a/Vision-GGUF", "pipeline_tag": "image-text-to-text"},
              {"id": "a/Embed-GGUF", "pipeline_tag": "feature-extraction"},
              {"id": "a/NoLabel-GGUF"},
              {"id": "a/Text-GGUF", "pipeline_tag": "text-generation"}]

    def search(self, *args):
        with mock.patch.object(hf, "_get_json", return_value=self.MODELS):
            return hf.search_repos(*args)

    def test_models_that_also_read_images_are_found(self):
        self.assertEqual(self.search(), ["a/Vision-GGUF", "a/Text-GGUF"])

    def test_unlabelled_models_only_when_searching(self):
        self.assertEqual(self.search("x"), ["a/Vision-GGUF", "a/NoLabel-GGUF", "a/Text-GGUF"])

    def test_limit_counts_chat_models(self):
        self.assertEqual(self.search(None, 1), ["a/Vision-GGUF"])


if __name__ == "__main__":
    unittest.main()


class ShortNames(unittest.TestCase):
    def test_missing_uploader_takes_the_best_known_source(self):
        found = ["someone/Qwen3-4B-GGUF-abliterated", "MaziyarPanahi/Qwen3-4B-GGUF",
                 "unsloth/Qwen3-4B-GGUF", "Qwen/Qwen3-4B-GGUF"]
        with mock.patch.object(hf, "search_repos", return_value=found), \
                mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            self.assertEqual(hf.resolve_repo("Qwen3-4B-GGUF"), "Qwen/Qwen3-4B-GGUF")
        self.assertIn("also: unsloth/Qwen3-4B-GGUF", err.getvalue())

    def test_unknown_short_name_suggests_close_ones(self):
        with mock.patch.object(hf, "search_repos", return_value=["a/Qwen3-4B-GGUF-x"]):
            with self.assertRaisesRegex(ValueError, "Similar: a/Qwen3-4B-GGUF-x"):
                hf.resolve_repo("Qwen3-4B")
