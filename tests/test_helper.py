"""A small helper (draft) model for a big one: `dofit run --helper` and the window's box."""
import contextlib
import io
import os
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest import mock

from dofit import gui, hardware, helper, planner

GB = 10 ** 9


def prof(size, vocab="gpt2/qwen2", n_vocab=151936, layers=4):
    return planner.ModelProfile(
        "m", "qwen2", layers, 1.0, "Q8_0", 32768, n_vocab, 896, 4864,
        [size // layers] * layers, [0] * layers, 0, 0, True, [1000] * layers, [False] * layers,
        vocab_id=vocab)


class Pair(unittest.TestCase):
    def test_same_family(self):
        self.assertEqual(helper.mismatch(prof(40 * GB), prof(GB)), "")
        self.assertEqual(helper.mismatch(prof(40 * GB), prof(GB, n_vocab=151936 - 100)), "")

    def test_other_tokens(self):
        for small in (prof(GB, vocab="llama/default"), prof(GB, n_vocab=32000)):
            self.assertIn("different tokens", helper.mismatch(prof(40 * GB), small))

    def test_unknown_vocabulary_is_left_to_llama_cpp(self):
        self.assertEqual(helper.mismatch(prof(40 * GB, vocab=""), prof(GB)), "")

    def test_not_smaller(self):
        self.assertIn("not smaller", helper.mismatch(prof(GB), prof(GB)))


class Place(unittest.TestCase):
    def hw(self, vram):
        gpus = [hardware.GPU("x", vram, vram, "cuda")] if vram else []
        return hardware.Hardware(32 * GB, 20 * GB, 0, 6, gpus)

    def test_gpu(self):
        h = helper.Helper(prof(GB // 2), "/s.gguf")
        need, hw = helper.place(h, self.hw(8 * GB), 8192)
        self.assertTrue(h.on_gpu)
        self.assertGreater(need, GB // 2)
        self.assertEqual(hw.ram_available, 20 * GB)
        a = helper.args(h, prof(40 * GB), NS(ngl=2, disk_streaming=False))
        self.assertEqual(a[:4], ["-md", "/s.gguf", "-ngld", "5"])
        self.assertIn("draft-simple", a)

    def test_ram_when_the_gpu_is_small_or_missing(self):
        for vram in (0, GB):
            h = helper.Helper(prof(GB // 2), "/s.gguf")
            need, hw = helper.place(h, self.hw(vram), 8192)
            self.assertEqual((h.on_gpu, need), (False, 0))
            self.assertLess(hw.ram_available, 19.6 * GB)
            self.assertEqual(helper.args(h, prof(40 * GB), NS(ngl=2, disk_streaming=False))[3], "0")

    def test_big_helper_is_noted(self):
        for size, noted in ((GB, False), (4 * GB, True)):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                helper.describe(helper.Helper(prof(size), "/s.gguf"), prof(10 * GB))
            self.assertEqual("may not make it faster" in out.getvalue(), noted)


class Settings(unittest.TestCase):
    def test_min_sure(self):
        dense, moe = prof(40 * GB), prof(40 * GB)
        moe.n_expert, moe.n_expert_used, moe.layer_expert_bytes = 128, 8, [GB] * 4
        for main, ngl, disk, want in ((dense, 2, True, 0.0), (dense, 2, False, 0.8),
                                      (dense, 0, False, 0.8), (dense, 5, False, 0.5),
                                      (moe, 5, False, 0.8), (moe, 5, True, 0.8)):
            with self.subTest(moe=main.is_moe, ngl=ngl, disk=disk):
                plan = NS(ngl=ngl, disk_streaming=disk)
                self.assertEqual(helper.min_sure(main, plan), want)

    def test_ignored_by_llama_cpp(self):
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "log")
            self.assertFalse(helper.ignored(log))
            for text, off in (("all good\n", False),
                              ("E spec: the target and draft vocabs are not compatible\n", True)):
                with open(log, "w", encoding="utf-8") as f:
                    f.write(text)
                self.assertEqual(helper.ignored(log), off)


class Window(unittest.TestCase):
    def test_args(self):
        c = [("small   (0.7 GB)", "/m/small.gguf")]
        for none in ("", " ", "none", gui.NO_HELPER):
            self.assertEqual(gui.helper_args(none, c), [])
        self.assertEqual(gui.helper_args("small   (0.7 GB)", c), ["--helper", "/m/small.gguf"])
        self.assertEqual(gui.helper_args("hf:a/b:Q8_0", c), ["--helper", "hf:a/b:Q8_0"])

    def test_choices_are_small_files(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.gguf")
            open(p, "w").close()
            models = [("a", p), ("gone", os.path.join(d, "b.gguf"))]
            self.assertEqual(gui.helper_choices(models), [("a", p)])
            with mock.patch("dofit.gui.HELPER_MAX", -1):
                self.assertEqual(gui.helper_choices(models), [])


if __name__ == "__main__":
    unittest.main()
