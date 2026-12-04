import os
import tempfile
import unittest

from dofit import ollama
from .helpers import Calibration, MiB, load_profile, test_machine


class Names(unittest.TestCase):
    def test_copy_name(self):
        self.assertEqual(ollama.copy_name("qwen36-iq4"), "qwen36-iq4:dofit")
        self.assertEqual(ollama.copy_name("qwen36-iq4:latest"), "qwen36-iq4:dofit")
        self.assertEqual(ollama.copy_name("qwen3:8b"), "qwen3:8b-dofit")
        self.assertEqual(ollama.copy_name("hf.co/u/repo:Q4_K_M"), "hf.co/u/repo:Q4_K_M-dofit")

    def test_model_file_from_modelfile(self):
        with tempfile.NamedTemporaryFile() as f:
            show = {"modelfile": f"# Modelfile\nFROM {f.name}\nTEMPLATE x\n"}
            self.assertEqual(ollama.model_file(show), f.name)
        self.assertIsNone(ollama.model_file({"modelfile": "FROM /no/such/blob\n"}))


class Context(unittest.TestCase):
    def test_moe_in_ram_gets_bigger_batch_and_context(self):
        p = load_profile("qwen3-30b-a3b")
        with Calibration():
            n_ctx, plan = ollama.choose_context(p, test_machine(ram_available=14e9),
                                                ollama.FIT_RESERVE_MIB * MiB)
        params = ollama.settings_for(p, plan, n_ctx)
        self.assertGreaterEqual(n_ctx, 8192)
        self.assertLessEqual(n_ctx, ollama.MAX_AUTO_CTX)
        self.assertEqual(params["num_batch"], 2048)

    def test_small_dense_model_keeps_default_batch(self):
        p = load_profile("qwen3-4b")
        with Calibration():
            n_ctx, plan = ollama.choose_context(p, test_machine(), ollama.FIT_RESERVE_MIB * MiB)
        self.assertNotIn("num_batch", ollama.settings_for(p, plan, n_ctx))

    def test_requested_context_is_kept(self):
        p = load_profile("qwen3-4b")
        with Calibration():
            n_ctx, _ = ollama.choose_context(p, test_machine(), ollama.FIT_RESERVE_MIB * MiB, 12000)
        self.assertEqual(n_ctx, 12000)


if __name__ == "__main__":
    unittest.main()


class Manifests(unittest.TestCase):
    def test_finds_v1_and_v2_layouts(self):
        import json
        from unittest import mock
        from dofit import cli
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "blobs"))
            man = {"layers": [{"mediaType": "application/vnd.ollama.image.model",
                               "digest": "sha256:abc"}]}
            # v2 (Ollama 0.40): the tag is a link to a manifest stored among the blobs
            v2 = os.path.join(root, "manifests-v2", "ollama.com", "library", "new")
            os.makedirs(v2)
            with open(os.path.join(root, "blobs", "sha256-man"), "w") as f:
                json.dump(man, f)
            os.symlink(os.path.join("..", "..", "..", "..", "blobs", "sha256-man"),
                       os.path.join(v2, "latest"))
            # v1: the tag is the manifest file itself
            v1 = os.path.join(root, "manifests", "registry.ollama.ai", "library", "old")
            os.makedirs(v1)
            with open(os.path.join(v1, "8b"), "w") as f:
                json.dump(man, f)
            with mock.patch.object(cli, "OLLAMA_DIRS", [root]):
                found = dict(cli.ollama_models())
        self.assertEqual(set(found), {"new:latest", "old:8b"})
        self.assertTrue(found["new:latest"].endswith(os.path.join("blobs", "sha256-abc")))
