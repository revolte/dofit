"""Small helpers of the Dofit window that need no display."""
import unittest

from dofit import gui


class ModelLabel(unittest.TestCase):
    def test_names(self):
        self.assertEqual(gui.model_label("hf:Qwen/Qwen3-8B-GGUF:Q4_K_M"), "Qwen3-8B-GGUF Q4_K_M")
        self.assertEqual(gui.model_label("/home/a b/out/my-model-Q4_K_M.gguf"), "my-model-Q4_K_M")
        self.assertEqual(gui.model_label("C:\\models\\x.GGUF".replace("\\", "/")), "x")


class Progress(unittest.TestCase):
    """The window reads the progress lines `dofit run` prints."""

    def test_loading(self):
        from dofit.run import load_line
        out = "Starting llama.cpp llama-server (log: x) ...\n\r" + load_line(8.04e9, 18.6e9, 6.2)
        self.assertEqual(gui.progress_step(out), ("Loading the model into memory: 43%", 43,
                                                  "8.0 of 18.6 GB read, 6 s so far"))
        self.assertEqual(gui.progress_step("\r" + load_line(None, 0, 12))[:2],
                         ("Loading the model into memory ...", None))
        self.assertEqual(gui.progress_step("\r" + load_line(19e9, 18.6e9, 15))[:2],
                         ("Getting the model ready ...", 99))
        self.assertEqual(gui.progress_step("Starting llama.cpp llama-server (log: x) ...\n")[1],
                         None)

    def test_download(self):
        line = "\r  downloading 1.23 / 20.00 GB (6%), 41 MB/s, 6m50s left   "
        self.assertEqual(gui.progress_step("Downloading x ...\n" + line),
                         ("Downloading the model: 6%", 6, "1.23 of 20.00 GB at 41 MB/s, 6m50s left"))

    def test_other(self):
        self.assertIsNone(gui.progress_step("dofit: model (3B)\n  machine: RAM\n"))


if __name__ == "__main__":
    unittest.main()
