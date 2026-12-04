import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from dofit import lmstudio

PLAN = SimpleNamespace(n_ctx=8192, ngl=42, n_cpu_moe=32, n_ubatch=2048, kv_type="f16")
MOE = SimpleNamespace(is_moe=True, n_nextn=1)


class Fields(unittest.TestCase):
    def test_moe_plan(self):
        f = lmstudio.lms_fields(PLAN, MOE, mtp=True)
        self.assertIs(f["llm.load.llama.autoFit"], False)
        self.assertEqual(f["llm.load.numParallelSessions"], 1)
        self.assertEqual((f["llm.load.llama.physicalBatchSize"], f["llm.load.llama.evalBatchSize"]),
                         (2048, 2048))
        args = {a["key"]: a["value"] for a in
                f["llm.load.llama.argumentsOverride"]["overrideParameters"]}
        self.assertEqual(args, {"--n-gpu-layers": "42", "--n-cpu-moe": "32", "--fit": "off"})
        self.assertIsNone(f["llm.load.llama.kCacheQuantizationType"])
        self.assertIs(f["llm.load.speculativeDecoding.draftMtp"], True)

    def test_dense_plan_quantized_kv_no_mtp_heads(self):
        plan = SimpleNamespace(n_ctx=4096, ngl=20, n_cpu_moe=0, n_ubatch=512, kv_type="q8_0")
        f = lmstudio.lms_fields(plan, SimpleNamespace(is_moe=False, n_nextn=0), mtp=False)
        keys = [a["key"] for a in f["llm.load.llama.argumentsOverride"]["overrideParameters"]]
        self.assertNotIn("--n-cpu-moe", keys)
        self.assertEqual(f["llm.load.llama.evalBatchSize"], 2048)
        self.assertEqual(f["llm.load.llama.vCacheQuantizationType"], {"checked": True, "value": "q8_0"})
        self.assertIsNone(f["llm.load.speculativeDecoding.draftMtp"])

    def test_keeps_users_other_llama_args(self):
        old = {"enabled": True, "disabledParameters": ["--foo"],
               "overrideParameters": [{"key": "--threads", "value": "8"},
                                      {"key": "-ub", "value": "256"}]}
        o = lmstudio.lms_fields(PLAN, MOE, True, old)["llm.load.llama.argumentsOverride"]
        keys = [a["key"] for a in o["overrideParameters"]]
        self.assertIn("--threads", keys)
        self.assertNotIn("-ub", keys)               # clashes with the plan's batch size
        self.assertEqual(o["disabledParameters"], ["--foo"])


class Config(unittest.TestCase):
    def test_update_keeps_other_fields_and_sections(self):
        cfg = {"preset": "x", "operation": {"fields": [{"key": "llm.prediction.temperature", "value": 0.2}]},
               "load": {"fields": [{"key": "llm.load.contextLength", "value": 4096},
                                   {"key": "llm.load.llama.tryMmap", "value": False}]}}
        out = lmstudio.update_config(cfg, {"llm.load.contextLength": 8192,
                                           "llm.load.llama.kCacheQuantizationType": None})
        self.assertEqual(out["preset"], "x")
        self.assertEqual(out["operation"], cfg["operation"])
        self.assertEqual(lmstudio.load_fields(out),
                         {"llm.load.llama.tryMmap": False, "llm.load.contextLength": 8192})


class Models(unittest.TestCase):
    def test_lists_chat_models_and_matches_names(self):
        with tempfile.TemporaryDirectory() as d:
            repo = os.path.join(d, "pub", "Repo-GGUF")
            os.makedirs(repo)
            for fn in ("m-Q4.gguf", "mmproj-F16.gguf", "big-00001-of-00002.gguf",
                       "big-00002-of-00002.gguf", "notes.txt"):
                open(os.path.join(repo, fn), "w").close()
            rels = [r for r, _ in lmstudio.lms_models(d)]
        self.assertEqual(rels, ["pub/Repo-GGUF/big-00001-of-00002.gguf", "pub/Repo-GGUF/m-Q4.gguf"])
        rel = "pub/Repo-GGUF/m-Q4.gguf"
        for name in (rel, "m-Q4.gguf", "pub/Repo-GGUF"):
            self.assertTrue(lmstudio.matches(rel, name))
        self.assertFalse(lmstudio.matches(rel, "m-Q4"))

    def test_undo_removes_a_file_that_did_not_exist_before(self):
        with tempfile.TemporaryDirectory() as home:
            os.makedirs(os.path.join(home, ".internal"))
            models = os.path.join(home, "models")
            with open(os.path.join(home, "settings.json"), "w") as f:
                json.dump({"downloadsFolder": models}, f)
            rel = "pub/Repo/m.gguf"
            os.makedirs(os.path.join(models, "pub", "Repo"))
            open(os.path.join(models, rel), "w").close()
            path = lmstudio.config_path(home, rel)
            os.makedirs(os.path.dirname(path))
            with open(path, "w") as f:
                f.write("{}")
            with open(path + lmstudio.BACKUP_SUFFIX, "w") as f:
                f.write(lmstudio.NO_FILE)
            with mock.patch("builtins.print"):
                self.assertEqual(lmstudio.main(["--undo", "m.gguf", "--lmstudio-home", home]), 0)
            self.assertEqual(os.listdir(os.path.dirname(path)), [])


if __name__ == "__main__":
    unittest.main()
