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


class SplitName(unittest.TestCase):
    def test_part_number_is_not_shown(self):
        self.assertEqual(gui.model_label("/m/Big-122B-Q3_K_XL-00001-of-00003.gguf"), "Big-122B-Q3_K_XL")
        self.assertEqual(gui.model_label("/m/my-model.gguf"), "my-model")


class Disk(unittest.TestCase):
    """A model bigger than the memory: the line `plan` and `run` print, and the window's label."""

    def line(self, moe, disk=26e9, total=57e9, speed=7.4):
        from types import SimpleNamespace as NS
        from dofit import planner
        return planner.disk_line(NS(is_moe=moe, total_bytes=total),
                                 NS(breakdown={"disk_bytes": disk} if disk else {}, est_tok_s=speed))

    def test_line(self):
        self.assertEqual(self.line(True), "about 26 of 57 GB stays on disk; up to 7 tok/s once "
                                          "warmed up, the first answers are slower")
        self.assertIn("read again for every token: very slow, about 0.08 tok/s",
                      self.line(False, speed=0.08))
        self.assertIn("about 1.2 of 1.9 GB", self.line(False, 1.2e9, 1.9e9))
        self.assertEqual(self.line(True, disk=0), "")

    def test_label_from_plan_and_run(self):
        for head in ("  disk     : ", "  disk   : "):
            out = "  memory : GPU 7 GB\n" + head + self.line(True) + "\n  speed  : ~7 tok/s\n"
            self.assertEqual(gui.disk_label(out), self.line(True))
        self.assertEqual(gui.disk_label("  note   : rarely used ones stay on disk\n"), "")


if __name__ == "__main__":
    unittest.main()
