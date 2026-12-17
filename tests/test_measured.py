"""The planner against real llama.cpp measurements (tests/data/measured.json).

Memory: llama.cpp's own buffer sizes, read from its log, for 11 configurations
(dense, sliding-window, partial offload, CPU-only, MoE with experts in RAM).
Speed: generation tok/s measured with the machine's probe calibration.
"""
import unittest

from dofit import planner

from .helpers import MiB, Calibration, load_measured, load_profile, test_machine

MEASURED = load_measured()


def _plan(case, hw, depth=planner.DEPTH_SHORT):
    p = load_profile(case["model"])
    # the recorded runs used llama.cpp's default batch (512)
    return planner.evaluate(p, hw, case["ngl"], case["n_cpu_moe"], case["n_ctx"],
                            case["kv_type"], depth=depth,
                            n_ubatch=case.get("n_ubatch", planner.N_UBATCH))


class MemoryMatchesLlamaCpp(unittest.TestCase):
    def test_buffers(self):
        hw = test_machine()
        for case in MEASURED["memory"]:
            pl = _plan(case, hw)
            label = f"{case['model']} ctx={case['n_ctx']} ngl={case['ngl']} " \
                    f"n_cpu_moe={case['n_cpu_moe']} kv={case['kv_type']}"
            for buf, measured in case["buffers"].items():
                if buf == "cpu_compute":
                    continue  # not modeled separately (small, inside the RAM reserve)
                predicted = pl.breakdown.get(buf, 0)
                # weights and KV are exact layouts; compute buffers are a fit
                tol = 48 * MiB if buf.endswith("compute") else max(2 * MiB, measured * 0.005)
                with self.subTest(case=label, buffer=buf):
                    self.assertAlmostEqual(predicted, measured, delta=tol)

    def test_total_gpu(self):
        hw = test_machine()
        for case in MEASURED["memory"]:
            pl = _plan(case, hw)
            measured = sum(v for k, v in case["buffers"].items() if k.startswith("gpu_"))
            with self.subTest(model=case["model"], ngl=case["ngl"], ctx=case["n_ctx"]):
                self.assertAlmostEqual(pl.gpu_bytes, measured, delta=max(measured * 0.02, 48 * MiB))


class SpeedMatchesMeasurement(unittest.TestCase):
    """GPU-only plans are accurate; plans that use the CPU are optimistic on the
    measurement laptop (its hybrid CPU's speed varies ~20% run to run), so they
    get a wider, one-sided band. Tightening these bands is a goal, not a given."""

    def check(self, measured_key, depth_key):
        for case in MEASURED["speed"]:
            if measured_key not in case:
                continue        # some runs measured only the start of a chat
            hw = test_machine(case["ram_available"], case["vram_free"])
            with Calibration(case["calibration"]):
                pl = _plan(case, hw, depth=case[depth_key])
            p = load_profile(case["model"])
            err = pl.est_tok_s / case[measured_key] - 1
            gpu_only = case["ngl"] == p.n_slots and not case["n_cpu_moe"]
            lo, hi = (-0.10, 0.10) if gpu_only else (-0.15, 0.40)
            with self.subTest(model=case["model"], ngl=case["ngl"],
                              n_cpu_moe=case["n_cpu_moe"], error=f"{err:+.0%}"):
                self.assertGreaterEqual(err, lo)
                self.assertLessEqual(err, hi)

    def test_chat_start(self):
        self.check("gen_tok_s", "gen_depth")

    def test_long_chat(self):
        self.check("long_gen_tok_s", "long_depth")

    def test_likely_range_holds_every_measurement(self):
        """The "likely X-Y tok/s" shown with a plan must contain what was measured."""
        for case in MEASURED["speed"]:
            hw = test_machine(case["ram_available"], case["vram_free"])
            for measured_key, depth_key in (("gen_tok_s", "gen_depth"),
                                            ("long_gen_tok_s", "long_depth")):
                if measured_key not in case:
                    continue
                with Calibration(case["calibration"]):
                    lo, hi = planner.speed_range(_plan(case, hw, depth=case[depth_key]))
                with self.subTest(model=case["model"], ngl=case["ngl"],
                                  n_cpu_moe=case["n_cpu_moe"], at=measured_key):
                    self.assertTrue(lo <= case[measured_key] <= hi,
                                    f"{case[measured_key]} not in {lo:.1f}-{hi:.1f}")


if __name__ == "__main__":
    unittest.main()
