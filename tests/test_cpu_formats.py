import dataclasses
import unittest

from dofit import hf, planner

from .helpers import load_profile, test_machine


class CpuFormats(unittest.TestCase):
    def test_file_type_names(self):
        self.assertEqual(planner.file_type_cost("Q4_K_M"), 1.0)
        self.assertEqual(planner.file_type_cost("IQ4_NL"), 1.0)
        self.assertEqual(planner.file_type_cost("UD-IQ3_XXS"), planner.CPU_FORMAT_COST["IQ3_XXS"])
        self.assertEqual(planner.file_type_cost("UD-IQ2_M"), planner.CPU_FORMAT_COST["IQ2_S"])
        self.assertEqual(planner.file_type_cost("IQ2_S"), planner.CPU_FORMAT_COST["IQ2_XS"])

    def scaled(self, name, quant, factor):
        ref = load_profile(name)
        a = hf.Variant("o/m", "Q4_K_M", [("a.gguf", 1000)], 1000)
        size = int(1000 * factor)
        return ref, hf.scaled_profile(ref, a, hf.Variant("o/m", quant, [("b.gguf", size)], size))

    def test_slow_format_costs_time_on_the_cpu_only(self):
        hw = test_machine(ram_available=20e9)
        _, slow = self.scaled("qwen3-8b", "IQ3_S", 0.75)
        plain = dataclasses.replace(slow, cpu_extra_bytes=[])
        speed = lambda p, ngl: planner.evaluate(p, hw, ngl, 0, 4096, "f16").est_tok_s
        self.assertLess(speed(slow, 0), 0.65 * speed(plain, 0))
        self.assertEqual(speed(slow, slow.n_slots), speed(plain, plain.n_slots))

    def test_smaller_iq3_s_is_slower_than_q4_k_on_the_cpu(self):
        # measured: 98 ms per token against 68 ms, although the file is smaller
        hw = test_machine(ram_available=20e9)
        q4, iq3 = self.scaled("qwen3-8b", "IQ3_S", 0.77)
        self.assertLess(planner.evaluate(iq3, hw, 0, 0, 4096, "f16").est_tok_s,
                        planner.evaluate(q4, hw, 0, 0, 4096, "f16").est_tok_s)

    def test_experts_are_not_charged(self):
        _, p = self.scaled("qwen3-30b-a3b", "IQ3_S", 0.75)
        for extra, layer, experts in zip(p.cpu_extra_bytes, p.layer_bytes, p.layer_expert_bytes):
            self.assertLessEqual(extra, layer - experts + 2)


if __name__ == "__main__":
    unittest.main()
