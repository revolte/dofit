import unittest
from types import SimpleNamespace

from modelfit import engines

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


class Slots(unittest.TestCase):
    def test_parallel_slots(self):
        from modelfit.run import parallel_slots
        self.assertEqual(parallel_slots([]), 1)
        self.assertEqual(parallel_slots(["-np", "2"]), 2)
        self.assertEqual(parallel_slots(["--parallel", "3", "-t", "8"]), 3)
        self.assertEqual(parallel_slots(["-np"]), 1)


if __name__ == "__main__":
    unittest.main()
