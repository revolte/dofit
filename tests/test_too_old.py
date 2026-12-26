"""A model newer than llama.cpp gets 'update llama.cpp', not a raw log or a GPU back-off."""
import unittest
from unittest import mock

from dofit import hardware, run

QWEN4_ON_B12921 = """0.00.287.962 E llama_model_load: error loading model: error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'
0.00.287.971 E cmn  common_init_: failed to load model 'x.gguf'
0.00.288.689 E srv  server_run_i: exiting due to model loading error"""


class TooOld(unittest.TestCase):
    def test_qwen4_on_an_old_build(self):
        with mock.patch.object(hardware, "is_android", return_value=False):
            msg = run.too_old(QWEN4_ON_B12921)
        self.assertIn("too old for this model (unknown pre-tokenizer type: 'qwen4')", msg)
        self.assertIn("github.com/ggml-org/llama.cpp/releases", msg)
        with mock.patch.object(hardware, "is_android", return_value=True):
            self.assertIn("pkg upgrade llama-cpp", run.too_old(QWEN4_ON_B12921))

    def test_other_failures_are_not_it(self):
        self.assertEqual(run.too_old("ggml_backend_cuda: failed to allocate: out of memory"), "")
        self.assertEqual(run.too_old(""), "")


if __name__ == "__main__":
    unittest.main()
