import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from dofit import engines

IK_HELP = "  -no-fmoe, --no-fused-moe  disable fused MoE\n  --spec-type SPEC  types: none, draft, mtp\n"
LLAMA_HELP = "--fit [on|off]  fit\n--spec-type none,draft-simple,draft-mtp,ngram-cache\n"


class Engines(unittest.TestCase):
    def setUp(self):
        engines._HELP.clear()
        engines._HELP.update({"/ik/llama-server": IK_HELP, "/lc/llama-server": LLAMA_HELP})

    def test_kind_from_help(self):
        self.assertEqual(engines.kind_of("/ik/llama-server"), "ik")
        self.assertEqual(engines.kind_of("/lc/llama-server"), "llama.cpp")

    def test_mtp_support(self):
        self.assertTrue(engines.supports_mtp("/ik/llama-server"))
        self.assertTrue(engines.supports_mtp("/lc/llama-server"))

    def test_ik_args_avoid_pinned_memory_and_use_template(self):
        plan = SimpleNamespace(n_cpu_moe=34, ram_bytes=7e9)
        args, env = engines.engine_args("ik", "/ik/llama-server", plan, mtp=True)
        self.assertEqual(env, {"GGML_CUDA_NO_PINNED": "1"})
        self.assertIn("--jinja", args)
        self.assertEqual(args[-2:], ["--spec-type", "mtp:n_max=3"])
        self.assertNotIn("--fit", args)

    def test_llama_cpp_args(self):
        plan = SimpleNamespace(n_cpu_moe=0, ram_bytes=0)
        args, env = engines.engine_args("llama.cpp", "/lc/llama-server", plan, mtp=False)
        self.assertEqual((args, env), (["--fit", "off"], {}))
        args, _ = engines.engine_args("llama.cpp", "/lc/llama-server", plan, mtp=True)
        self.assertIn("draft-mtp", args)


class Dollama(unittest.TestCase):
    def setUp(self):
        engines._HELP.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def exe(self, folder, info=None):
        d = os.path.join(self.tmp.name, folder)
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, engines.SERVER_EXE)
        with open(p, "w") as f:
            f.write("")
        os.chmod(p, 0o755)
        engines._HELP[p] = LLAMA_HELP
        if info is not None:
            with open(os.path.join(d, "dollama.json"), "w") as f:
                json.dump(info, f)
        return p

    def test_kind_and_description_from_dollama_json(self):
        info = {"name": "dollama", "version": "0.1.0", "llama_cpp": "b13501",
                "patches": ["0001-server-checkpoint"]}
        p = self.exe("dollama/bin", info)
        self.assertEqual(engines.kind_of(p), "dollama")
        self.assertEqual(engines.describe("dollama", p), "Dollama 0.1.0 (llama.cpp b13501, 1 patch)")
        self.assertEqual(engines.describe("llama.cpp", p), "llama.cpp")

    def test_other_json_is_not_dollama(self):
        p = self.exe("lc", {"name": "something-else"})
        self.assertEqual(engines.kind_of(p), "llama.cpp")

    def test_dollama_comes_first_and_takes_llama_cpp_flags(self):
        dol = self.exe("dollama/bin", {"name": "dollama"})
        lc = self.exe("llama.cpp/build/bin")
        with mock.patch.object(engines, "DOLLAMA_DIRS", [os.path.dirname(dol)]), \
                mock.patch.object(engines, "LLAMA_DIRS", [os.path.dirname(lc)]), \
                mock.patch.object(engines, "IK_DIRS", []), \
                mock.patch.object(engines.shutil, "which", return_value=None), \
                mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(engines.find_engines(), [("dollama", dol), ("llama.cpp", lc)])
        plan = SimpleNamespace(n_cpu_moe=0, ram_bytes=0)
        args, env = engines.engine_args("dollama", dol, plan, mtp=True)
        self.assertEqual(args[:2], ["--fit", "off"])
        self.assertIn("draft-mtp", args)

    def test_same_binary_found_twice_is_listed_once(self):
        dol = self.exe("dollama/bin", {"name": "dollama"})
        with mock.patch.object(engines, "DOLLAMA_DIRS", [os.path.dirname(dol)]), \
                mock.patch.object(engines, "LLAMA_DIRS", [os.path.dirname(dol)]), \
                mock.patch.object(engines, "IK_DIRS", []), \
                mock.patch.object(engines.shutil, "which", return_value=None), \
                mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(engines.find_engines(), [("dollama", dol)])

    def test_bench_prefers_dollama_and_skips_ik(self):
        from dofit import bench
        with mock.patch.object(engines, "find_engines",
                               return_value=[("ik", "/ik/llama-server"), ("dollama", "/d/llama-server")]):
            self.assertEqual(bench.find_server(), "/d/llama-server")


class Slots(unittest.TestCase):
    def test_parallel_slots(self):
        from dofit.run import parallel_slots
        self.assertEqual(parallel_slots([]), 1)
        self.assertEqual(parallel_slots(["-np", "2"]), 2)
        self.assertEqual(parallel_slots(["--parallel", "3", "-t", "8"]), 3)
        self.assertEqual(parallel_slots(["-np"]), 1)


if __name__ == "__main__":
    unittest.main()
