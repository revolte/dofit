"""llama.cpp's GPU cache of recently used MoE experts (--moe-cache-mib), offered by `run
--moe-cache on` and `bench --moe-cache`: every expert in RAM, the freed GPU memory as the cache."""
import unittest

from dofit import engines, hardware, planner, run
from tests.helpers import GiB, MiB, load_profile, test_machine as laptop


def p16v(ram_available=24e9, vram_free=int(7.6 * GiB)):
    """ThinkPad P16v: RTX 2000 Ada 8 GB, 30 GB RAM."""
    hw = hardware.Hardware(30 * GiB, int(ram_available), 0, 6)
    hw.gpus.append(hardware.GPU("RTX 2000 Ada", 8 * GiB, vram_free, "cuda"))
    return hw


class MoeCachePlan(unittest.TestCase):
    def setUp(self):
        self.p = load_profile("qwen3.6-35b-a3b-mtp")

    def test_all_experts_in_ram_and_cache_fills_the_gpu(self):
        hw = p16v()
        plan, _ = planner.make_plan(self.p, hw)
        self.assertTrue(0 < plan.n_cpu_moe < self.p.n_layers)
        c, why = planner.moe_cache_plan(self.p, hw, plan)
        self.assertIsNone(why)
        self.assertEqual(c.n_cpu_moe, self.p.n_layers)
        self.assertEqual((c.ngl, c.n_ctx, c.kv_type, c.n_ubatch),
                         (plan.ngl, plan.n_ctx, plan.kv_type, plan.n_ubatch))
        # about the GPU memory of the expert layers it replaces (less its own margin)
        static_experts = sum(self.p.layer_expert_bytes[plan.n_cpu_moe:])
        self.assertAlmostEqual(c.moe_cache_mib * MiB / static_experts, 1, delta=0.1)
        self.assertLessEqual(c.gpu_bytes, hw.vram_free - planner.GPU_RESERVE)
        self.assertEqual(c.breakdown["gpu_moe_cache"], c.moe_cache_mib * MiB)
        self.assertIn("cache of recently used experts", c.strategy)
        args = c.server_args("m.gguf", 6)
        self.assertEqual(args[args.index("--n-cpu-moe") + 1], str(self.p.n_layers))
        self.assertEqual(args[args.index("--moe-cache-mib") + 1], str(c.moe_cache_mib))
        self.assertEqual(args[args.index("--moe-cache-cpu-share") + 1], "0.8")
        self.assertNotIn("--moe-cache-mib", plan.server_args("m.gguf", 6))

    def test_hit_rate_and_speed_range(self):
        hw = p16v()
        plan, _ = planner.make_plan(self.p, hw)
        c, _ = planner.moe_cache_plan(self.p, hw, plan)
        self.assertTrue(0.6 < c.breakdown["moe_cache_hit"] <= 0.95)
        lo, hi = planner.speed_range(c)
        self.assertLess(lo, c.est_tok_s)
        self.assertGreater(hi, c.est_tok_s)
        self.assertGreater(c.est_tok_s, plan.est_tok_s)
        # the CPU computes most of what the cache misses; the rest crosses PCIe
        self.assertLess(c.breakdown["read_cpu"], plan.breakdown["read_cpu"])
        self.assertGreater(c.breakdown["read_upload"], 0)

    def test_hit_rate_curve(self):
        self.assertEqual(planner.moe_cache_hit_rate(0), 0)
        self.assertAlmostEqual(planner.moe_cache_hit_rate(0.1), 0.69)
        self.assertEqual(planner.moe_cache_hit_rate(0.9), 0.95)

    def test_reserve_shrinks_the_cache(self):
        hw = p16v()
        plan, _ = planner.make_plan(self.p, hw)
        c1, _ = planner.moe_cache_plan(self.p, hw, plan)
        c2, _ = planner.moe_cache_plan(self.p, hw, plan, planner.GPU_RESERVE + 800 * MiB)
        self.assertAlmostEqual(c1.moe_cache_mib - c2.moe_cache_mib, 800, delta=1)

    def test_not_when_experts_do_not_fit_in_ram(self):
        # the reference laptop: experts partly from disk, where the cache measured slower
        hw = laptop(ram_available=11e9)
        plan, _ = planner.make_plan(self.p, hw)
        c, why = planner.moe_cache_plan(self.p, hw, plan)
        self.assertIsNone(c)
        self.assertIn("RAM", why)

    def test_not_when_little_gpu_memory_is_left(self):
        hw = p16v()
        plan, _ = planner.make_plan(self.p, hw)
        c, why = planner.moe_cache_plan(self.p, hw, plan, hw.vram_free - 3 * GiB)
        self.assertIsNone(c)
        self.assertIn("left for the cache", why)

    def test_not_for_dense_or_fully_on_gpu(self):
        hw = p16v()
        dense = load_profile("qwen3-4b")
        plan, _ = planner.make_plan(dense, hw)
        self.assertEqual(planner.moe_cache_plan(dense, hw, plan)[1], "not a MoE model")
        big = p16v(ram_available=60e9, vram_free=40 * GiB)
        plan, _ = planner.make_plan(self.p, big)
        self.assertEqual(plan.n_cpu_moe, 0)
        self.assertIn("already fits", planner.moe_cache_plan(self.p, big, plan)[1])


class RunWithCache(unittest.TestCase):
    def setUp(self):
        self.p = load_profile("qwen3.6-35b-a3b-mtp")
        self.hw = p16v()
        self.plan, _ = planner.make_plan(self.p, self.hw)
        engines._HELP.clear()
        engines._HELP.update({"/new/llama-server": "--moe-cache-mib N  size\n--moe-cache-cpu-share F\n",
                              "/mid/llama-server": "--moe-cache-mib N  size\n",
                              "/old/llama-server": "--fit [on|off]\n"})

    def test_support_from_help(self):
        self.assertTrue(engines.supports_moe_cache("/new/llama-server"))
        self.assertFalse(engines.supports_moe_cache("/old/llama-server"))

    def test_old_build_or_ik_keeps_the_plan(self):
        for kind, server in (("llama.cpp", "/old/llama-server"), ("llama.cpp", "/mid/llama-server"), ("ik", "/new/llama-server")):
            plan, _ = planner.make_plan(self.p, self.hw)
            out = run.with_moe_cache(self.p, self.hw, plan, kind, server, planner.GPU_RESERVE)
            self.assertIs(out, plan)
            self.assertEqual(out.moe_cache_mib, 0)
            self.assertIn("b12191", out.notes[-1])

    def test_silent_when_not_asked(self):
        dense = load_profile("qwen3-4b")
        plan, _ = planner.make_plan(dense, self.hw)
        n = len(plan.notes)
        run.with_moe_cache(dense, self.hw, plan, "llama.cpp", "/new/llama-server",
                           planner.GPU_RESERVE, asked=False)
        self.assertEqual(len(plan.notes), n)

    def test_old_build_is_told_to_update(self):
        out = run.with_moe_cache(self.p, self.hw, self.plan, "llama.cpp", "/old/llama-server",
                                 planner.GPU_RESERVE, asked=False)
        self.assertIn("b12191", out.notes[-1])

    def test_new_build_gets_the_cache(self):
        out = run.with_moe_cache(self.p, self.hw, self.plan, "llama.cpp", "/new/llama-server",
                                 planner.GPU_RESERVE)
        self.assertGreater(out.moe_cache_mib, 0)

    def test_dollama_gets_the_cache_too(self):
        plan, _ = planner.make_plan(self.p, self.hw)
        out = run.with_moe_cache(self.p, self.hw, plan, "dollama", "/new/llama-server", planner.GPU_RESERVE)
        self.assertGreater(out.moe_cache_mib, 0)

    def test_back_off_shrinks_then_drops_the_cache(self):
        c, _ = planner.moe_cache_plan(self.p, self.hw, self.plan)
        b1 = run.back_off(self.p, self.hw, c)
        self.assertAlmostEqual(b1.moe_cache_mib, c.moe_cache_mib // 2, delta=1)
        self.assertEqual(b1.n_ubatch, c.n_ubatch)
        b = b1
        while b.moe_cache_mib:
            b = run.back_off(self.p, self.hw, b)
        self.assertEqual(b.n_cpu_moe, self.p.n_layers)
        self.assertLess(b.gpu_bytes, b1.gpu_bytes)
        self.assertNotIn("--moe-cache-mib", b.server_args("m.gguf", 6))


if __name__ == "__main__":
    unittest.main()
