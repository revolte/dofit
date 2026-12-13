"""Small helpers of the Dofit window that need no display."""
import unittest

from dofit import gui


class ModelLabel(unittest.TestCase):
    def test_names(self):
        self.assertEqual(gui.model_label("hf:Qwen/Qwen3-8B-GGUF:Q4_K_M"), "Qwen3-8B-GGUF Q4_K_M")
        self.assertEqual(gui.model_label("/home/a b/out/my-model-Q4_K_M.gguf"), "my-model-Q4_K_M")
        self.assertEqual(gui.model_label("C:\\models\\x.GGUF".replace("\\", "/")), "x")


if __name__ == "__main__":
    unittest.main()
