import unittest

from dofit import hardware, planner, run

from .helpers import GiB, MiB, load_profile, test_machine


class Plans(unittest.TestCase):
    def test_small_model_fully_on_gpu(self):
        p = load_profile("qwen3-4b")
        plan, _ = planner.make_plan(p, test_machine())
        self.assertEqual(plan.strategy, "full GPU")
        self.assertEqual(plan.ngl, p.n_slots)
        self.assertLessEqual(plan.gpu_bytes, test_machine().vram_free - planner.GPU_RESERVE)

    def test_never_exceeds_free_vram(self):
        for name in ("qwen3-4b", "qwen3-8b", "gemma3-4b", "qwen3-30b-a3b", "hybrid-35b-a3b"):
            p = load_profile(name)
            for vram_gb in (2, 4, 6, 8, 12, 24):
                for ctx in (4096, 32768):
                    hw = hardware.manual(16, vram_gb)
                    plan, _ = planner.make_plan(p, hw, n_ctx=ctx)
                    with self.subTest(model=name, vram=vram_gb, ctx=ctx):
                        self.assertLessEqual(plan.gpu_bytes, hw.vram_free - planner.GPU_RESERVE)

    def test_no_gpu(self):
        p = load_profile("qwen3-8b")
        plan, _ = planner.make_plan(p, hardware.manual(8))
        self.assertEqual(plan.ngl, 0)
        self.assertEqual(plan.gpu_bytes, 0)
        self.assertEqual(plan.strategy, "CPU only")
        self.assertFalse(plan.disk_streaming)

    def test_moe_keeps_experts_in_ram(self):
        p = load_profile("qwen3-30b-a3b")
        plan, _ = planner.make_plan(p, test_machine())
        self.assertTrue(p.is_moe)
        self.assertEqual(plan.ngl, p.n_slots)          # attention etc. all on GPU
        self.assertGreater(plan.n_cpu_moe, 0)          # experts partly in RAM
        self.assertLess(plan.n_cpu_moe, p.n_layers)
        self.assertGreater(plan.est_tok_s, 10)

    def test_more_experts_read_more_from_disk(self):
        p = load_profile("qwen3-30b-a3b")
        self.assertAlmostEqual(planner.moe_miss_slope(p), 0.09)                # 128 experts
        for n, slope in ((8, 0.09), (256, 0.222), (384, 0.222)):
            p.n_expert = n
            self.assertAlmostEqual(planner.moe_miss_slope(p), slope, places=3)

    def test_too_big_streams_from_disk(self):
        p = load_profile("qwen3-8b")
        plan, _ = planner.make_plan(p, hardware.manual(4))
        self.assertTrue(plan.disk_streaming)
        self.assertTrue(any("disk" in n for n in plan.notes))

    def test_context_clamped_to_training_length(self):
        p = load_profile("qwen3-4b")
        plan, _ = planner.make_plan(p, test_machine(), n_ctx=10 ** 7)
        self.assertEqual(plan.n_ctx, p.n_ctx_train)

    def test_kv_cache_grows_with_context(self):
        p = load_profile("qwen3-4b")
        small = planner.kv_bytes(p, 4096, "f16", range(p.n_layers))
        self.assertEqual(planner.kv_bytes(p, 8192, "f16", range(p.n_layers)), 2 * small)
        self.assertLess(planner.kv_bytes(p, 4096, "q8_0", range(p.n_layers)), small)

    def test_sliding_window_cache_is_capped(self):
        p = load_profile("gemma3-4b")
        swa = [i for i, s in enumerate(p.is_swa) if s]
        self.assertTrue(swa)
        self.assertEqual(planner.kv_bytes(p, 32768, "f16", swa),
                         planner.kv_bytes(p, 131072, "f16", swa))

    def test_hybrid_recurrent_model(self):
        p = load_profile("hybrid-35b-a3b")
        self.assertEqual((p.n_layers, p.n_nextn, p.n_slots), (40, 1, 42))
        self.assertEqual(sum(p.is_recr), 30)
        attn = [i for i in range(p.n_layers) if not p.is_recr[i]]
        # only the 10 attention layers grow with the context
        self.assertEqual(planner.kv_bytes(p, 8192, "f16", range(p.n_layers)),
                         planner.kv_bytes(p, 8192, "f16", attn))

    def test_moe_with_experts_in_ram_reads_prompts_in_big_batches(self):
        p = load_profile("qwen3-30b-a3b")
        hw = test_machine()
        moe = planner.evaluate(p, hw, p.n_slots, 20, 8192, "f16")
        gpu = planner.evaluate(p, hw, p.n_slots, 0, 8192, "f16")
        self.assertEqual(moe.n_ubatch, planner.MOE_UBATCH)
        self.assertEqual(gpu.n_ubatch, planner.N_UBATCH)
        args = moe.server_args("m", 6)
        self.assertEqual(args[args.index("-ub") + 1], str(planner.MOE_UBATCH))
        self.assertNotIn("-ub", gpu.server_args("m", 6))
        small = planner.evaluate(p, hw, p.n_slots, 20, 8192, "f16", n_ubatch=512)
        self.assertEqual(moe.breakdown["gpu_compute"] - small.breakdown["gpu_compute"],
                         planner.MOE_UBATCH_EXTRA)

    def test_server_args(self):
        plan = planner.Plan("MoE", 8192, "q8_0", 49, n_cpu_moe=37)
        a = plan.server_args("m.gguf", 16)
        self.assertEqual(a[:2], ["-m", "m.gguf"])
        self.assertIn("--n-cpu-moe", a)
        self.assertEqual(a[a.index("-ctk") + 1], "q8_0")
        self.assertNotIn("-ctk", planner.Plan("GPU", 4096, "f16", 37).server_args("m", 4))


class BackOff(unittest.TestCase):
    def test_big_prompt_batch_goes_first(self):
        p = load_profile("qwen3-30b-a3b")
        hw = test_machine()
        plan = planner.evaluate(p, hw, p.n_slots, 20, 8192, "f16")
        self.assertEqual(plan.n_ubatch, planner.MOE_UBATCH)
        smaller = run.back_off(p, hw, plan)
        self.assertEqual((smaller.n_ubatch, smaller.n_cpu_moe), (planner.N_UBATCH, 20))
        self.assertLess(smaller.gpu_bytes, plan.gpu_bytes)
        again = run.back_off(p, hw, smaller)
        self.assertEqual(again.n_ubatch, planner.N_UBATCH)   # stays small
        self.assertGreater(again.n_cpu_moe, 20)

    def test_moe_moves_more_experts_to_ram(self):
        p = load_profile("qwen3-30b-a3b")
        hw = test_machine()
        plan, _ = planner.make_plan(p, hw)
        plan = run.back_off(p, hw, plan)          # first step: smaller prompt batch
        smaller = run.back_off(p, hw, plan)
        self.assertGreater(smaller.n_cpu_moe, plan.n_cpu_moe)
        self.assertLess(smaller.gpu_bytes, plan.gpu_bytes)

    def test_dense_moves_layers_to_cpu_until_none_left(self):
        p = load_profile("qwen3-8b")
        hw = test_machine()
        plan, _ = planner.make_plan(p, hw)
        steps = 0
        while plan is not None:
            nxt = run.back_off(p, hw, plan)
            if nxt is not None:
                self.assertLess(nxt.ngl, plan.ngl)
            plan, steps = nxt, steps + 1
        self.assertLess(steps, 15)


class Hardware(unittest.TestCase):
    def test_manual(self):
        hw = hardware.manual(8, 4)
        self.assertEqual(hw.ram_total, 8 * GiB)
        self.assertEqual(hw.vram_free, 4 * GiB)
        self.assertEqual(hardware.manual(8).gpus, [])

    def test_detect_runs(self):
        hw = hardware.detect()
        self.assertGreater(hw.ram_total, 256 * MiB)
        self.assertGreaterEqual(hw.cpu_threads, 1)

    def test_cpulist(self):
        self.assertEqual(hardware._cpulist("0-3,8,10-11\n"), {0, 1, 2, 3, 8, 10, 11})
        self.assertEqual(hardware._cpulist(""), set())

    def test_performance_cores(self):
        perf = hardware.performance_cores()
        if perf is not None:   # hybrid CPU: fewer fast cores than cores in all
            self.assertLess(perf, hardware.physical_cores())

    def test_calibrated_thread_count(self):
        import json, os, tempfile
        hw = hardware.manual(16, threads=14)
        mid = hardware.machine_id(hw)
        saved_path, saved_cal = planner.CAL_PATH, dict(planner.CAL)
        with tempfile.TemporaryDirectory() as d:
            planner.CAL_PATH = os.path.join(d, "calibration.json")
            try:
                planner.load_calibration(mid, hw)
                self.assertEqual(hw.cpu_threads, 14)            # no probe yet: unchanged
                with open(planner.CAL_PATH, "w") as f:
                    json.dump({mid: {"cpu_bw": 50e9, "threads": 14, "best_threads": 6}}, f)
                planner.load_calibration(mid, hw)
                self.assertEqual(hw.cpu_threads, 6)
            finally:
                planner.CAL_PATH = saved_path
                planner.CAL.clear()
                planner.CAL.update(saved_cal)


if __name__ == "__main__":
    unittest.main()
