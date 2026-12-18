import os
import tempfile
import unittest
from types import SimpleNamespace

from dofit import jan

JAN_YML = """model_path: llamacpp/models/m/model.gguf
name: m
size_bytes: 123
embedding: false
template_kwargs: []
ubatch_size: 512
"""


class Yaml(unittest.TestCase):
    def test_update_keeps_other_lines_and_quotes_on(self):
        out = jan.update_yml(JAN_YML, {"ubatch_size": 2048, "flash_attn": "on", "mtp": True,
                                       "n_cpu_moe": None})
        self.assertIn("template_kwargs: []\n", out)
        self.assertIn("ubatch_size: 2048\n", out)
        self.assertNotIn("ubatch_size: 512", out)
        self.assertIn("flash_attn: 'on'\n", out)      # unquoted `on` is a boolean in YAML 1.1
        self.assertIn("mtp: true\n", out)
        self.assertNotIn("n_cpu_moe", out)

    def test_remove_and_read_back(self):
        out = jan.update_yml(JAN_YML, {"ubatch_size": None})
        self.assertNotIn("ubatch_size", out)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "model.yml")
            with open(p, "w") as f:
                f.write(jan.update_yml(JAN_YML, {"flash_attn": "on", "ctx_size": 8192}))
            cfg = jan.read_yml(p)
        self.assertEqual(cfg["flash_attn"], "on")
        self.assertEqual(cfg["ctx_size"], 8192)
        self.assertIs(cfg["embedding"], False)
        self.assertEqual(cfg["template_kwargs"], "[]")  # lists: raw text, never rewritten


class Settings(unittest.TestCase):
    def test_moe_plan_with_mtp(self):
        plan = SimpleNamespace(n_ctx=8192, ngl=42, n_cpu_moe=30, n_ubatch=2048, kv_type="f16")
        p = SimpleNamespace(is_moe=True, n_nextn=1)
        s = jan.jan_settings(plan, p, mtp=True)
        self.assertEqual((s["n_gpu_layers"], s["n_cpu_moe"], s["ubatch_size"], s["batch_size"]),
                         (42, 30, 2048, 2048))
        self.assertEqual((s["mtp"], s["mtp_layers"], s["spec_draft_n_max"]), (True, 1, 3))
        self.assertEqual(s["parallel"], 1)
        self.assertIsNone(s["cache_type_k"])

    def test_dense_plan_without_mtp_resets_to_jan_defaults(self):
        plan = SimpleNamespace(n_ctx=4096, ngl=20, n_cpu_moe=0, n_ubatch=512, kv_type="q8_0")
        p = SimpleNamespace(is_moe=False, n_nextn=0)
        s = jan.jan_settings(plan, p, mtp=False)
        self.assertIsNone(s["n_cpu_moe"])
        self.assertIsNone(s["ubatch_size"])
        self.assertIs(s["mtp"], False)
        self.assertIsNone(s["spec_draft_n_max"])
        self.assertNotIn("mtp_layers", s)
        self.assertEqual(s["cache_type_k"], "q8_0")


class Models(unittest.TestCase):
    def test_lists_models_relative_and_absolute(self):
        absolute = os.path.abspath("/models/b.gguf")      # with a drive letter on Windows
        with tempfile.TemporaryDirectory() as data:
            for mid, mp in (("a", "llamacpp/models/a/model.gguf"), ("org/b", absolute)):
                d = os.path.join(data, "llamacpp", "models", *mid.split("/"))
                os.makedirs(d)
                with open(os.path.join(d, "model.yml"), "w") as f:
                    f.write(f"model_path: {mp}\nname: x\n")
            found = {m[0]: m[2] for m in jan.jan_models(data)}
        self.assertEqual(set(found), {"a", "org/b"})
        self.assertTrue(found["a"].endswith(os.path.join("llamacpp", "models", "a", "model.gguf")))
        self.assertEqual(found["org/b"], absolute)

    def test_global_fit_setting(self):
        with tempfile.TemporaryDirectory() as data:
            os.makedirs(os.path.join(data, "llamacpp"))
            with open(os.path.join(data, "llamacpp", "settings.json"), "w") as f:
                f.write('[{"key": "fit", "controllerProps": {"value": true}}]')
            self.assertTrue(jan.global_fit_on(data))
        self.assertFalse(jan.global_fit_on("/nonexistent"))


if __name__ == "__main__":
    unittest.main()
