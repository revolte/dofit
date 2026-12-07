"""Hugging Face listing and recommend logic, with the network mocked out."""
import dataclasses
import unittest
from unittest import mock

from dofit import hardware, hf, recommend

from .helpers import load_profile, test_machine

GB = 10 ** 9


def tree(*files):
    return [{"path": p, "size": 100, "lfs": {"size": s}} for p, s in files]


TREE = tree(
    ("Model-7B-Q2_K.gguf", 3 * GB),
    ("Model-7B-Q4_K_M.gguf", 4 * GB),
    ("Model-7B-Q8_0.gguf", 8 * GB),
    ("BF16/Model-7B-BF16-00001-of-00002.gguf", 7 * GB),
    ("BF16/Model-7B-BF16-00002-of-00002.gguf", 7 * GB),
    ("Model-7B-noMTP-Q4_K_M.gguf", 4 * GB),
    ("mmproj-Model-7B-F16.gguf", GB // 2),
    ("Model-0.5B-draft-Q8_0.gguf", GB // 2),
    ("README.md", 1000),
)


class ListsVariants(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(hf, "_get_json", return_value=TREE)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_main_family_only(self):
        vs = hf.list_variants("u/Model-7B-GGUF")
        self.assertEqual([v.quant for v in vs], ["Q2_K", "Q4_K_M", "Q8_0", "BF16"])
        self.assertTrue(all(v.stem == "model-7b" for v in vs))

    def test_shards_are_merged(self):
        bf16 = [v for v in hf.list_variants("u/M") if v.quant == "BF16"][0]
        self.assertEqual(len(bf16.files), 2)
        self.assertEqual(bf16.size, 14 * GB)
        self.assertTrue(bf16.files[0][0].endswith("00001-of-00002.gguf"))

    def test_helpers_skipped(self):
        names = [p for v in hf.list_variants("u/M", all_families=True) for p, _ in v.files]
        self.assertFalse(any("mmproj" in n or "draft" in n for n in names))
        self.assertTrue(any("noMTP" in n for n in names))

    def test_find_variant(self):
        self.assertEqual(hf.find_variant("u/M:q8_0").size, 8 * GB)
        self.assertEqual(hf.find_variant("u/M").quant, "Q4_K_M")
        with self.assertRaisesRegex(ValueError, "available: Q2_K"):
            hf.find_variant("u/M:IQ1_S")


class QuantNames(unittest.TestCase):
    def test_quant_regex(self):
        for name, quant in [("x-UD-Q4_K_XL.gguf", "UD-Q4_K_XL"), ("x.IQ2_XXS.gguf", "IQ2_XXS"),
                            ("x-q5_k_m.gguf", "q5_k_m"), ("x-MXFP4_MOE.gguf", "MXFP4_MOE"),
                            ("x-Q4_0.gguf", "Q4_0")]:
            self.assertEqual(hf.QUANT_RE.findall(name) and
                             list(hf.QUANT_RE.finditer(name))[-1].group(0), quant)


class Recommends(unittest.TestCase):
    """Use the real Qwen3-30B-A3B profile as the Q4_K_M reference of a fake repo."""

    def setUp(self):
        self.ref = load_profile("qwen3-30b-a3b")
        size = self.ref.total_bytes
        self.variants = [hf.Variant("u/Q30", q, [(f"q30-{q}.gguf", int(size * f))],
                                    int(size * f), "q30")
                         for q, f in (("Q2_K", 0.62), ("Q4_K_M", 1.0), ("Q6_K", 1.35),
                                      ("Q8_0", 1.75))]
        mocks = [mock.patch.object(hf, "list_variants", return_value=self.variants),
                 mock.patch.object(hf, "fetch_profile", side_effect=self.fetch)]
        for m in mocks:
            m.start()
            self.addCleanup(m.stop)

    def fetch(self, v):
        ref_v = self.variants[1]
        return (self.ref if v is ref_v else hf.scaled_profile(self.ref, ref_v, v)), 0

    def test_picks_best_quality_that_is_fast_enough(self):
        r = recommend.evaluate_repo("u/Q30", test_machine(), 8192, 10)
        self.assertIn(r["variant"].quant, ("Q4_K_M", "Q6_K"))  # never Q8_0 (> MAX_BPW)
        self.assertGreaterEqual(r["plan"].est_tok_s, 10)

    def test_lower_bar_never_picks_above_q6(self):
        r = recommend.evaluate_repo("u/Q30", hardware.manual(64, 24), 8192, 1)
        self.assertEqual(r["variant"].quant, "Q6_K")

    def test_too_big(self):
        r = recommend.evaluate_repo("u/Q30", hardware.manual(2), 8192, 10)
        self.assertTrue(r.get("too_big"))

    def test_moe_bigger_than_memory_is_planned(self):
        # a MoE file larger than RAM + VRAM streams experts from disk: plan it, let
        # the speed estimate decide (here: too slow at 10 tok/s, but not "too big")
        r = recommend.evaluate_repo("u/Q30", hardware.manual(8), 8192, 10)
        self.assertFalse(r.get("too_big"))
        self.assertIn("plan", r)

    def test_too_slow(self):
        r = recommend.evaluate_repo("u/Q30", hardware.manual(16), 8192, 500)
        self.assertTrue(r.get("too_slow"))

    def only(self, *quants):
        keep = [v for v in self.variants if v.quant in quants]
        return mock.patch.object(hf, "list_variants", return_value=keep)

    def test_files_below_the_quality_floor_are_not_recommended(self):
        tiny = hf.Variant("u/Q30", "IQ2_XXS", [("q30-IQ2_XXS.gguf", 1)],
                          int(self.ref.total_bytes * 0.5), "q30")
        self.variants.insert(0, tiny)
        hw = hardware.manual(64, 24)
        with self.only("IQ2_XXS"), \
                mock.patch.object(hf, "fetch_profile", side_effect=lambda v: (
                    hf.scaled_profile(self.ref, self.variants[2], v), 0)):
            r = recommend.evaluate_repo("u/Q30", hw, 8192, 1)
            self.assertTrue(r["low_quality"])
            self.assertLess(r["bpw"], recommend.MIN_BPW)
            r = recommend.evaluate_repo("u/Q30", hw, 8192, 1, min_bits=0)
            self.assertFalse(r.get("low_quality"))
        with mock.patch.object(hf, "fetch_profile", side_effect=lambda v: (
                self.ref if v.quant == "Q4_K_M" else
                hf.scaled_profile(self.ref, self.variants[2], v), 0)):
            r = recommend.evaluate_repo("u/Q30", hw, 8192, 1)     # better files exist
        self.assertFalse(r.get("low_quality"))
        self.assertGreaterEqual(r["bpw"], recommend.MIN_BPW)

    def test_a_model_published_only_as_q8_is_still_recommended(self):
        q8 = self.variants[3]
        with self.only("Q8_0"), mock.patch.object(hf, "fetch_profile", return_value=(
                hf.scaled_profile(self.ref, self.variants[1], q8), 0)):
            r = recommend.evaluate_repo("u/Q30", hardware.manual(64, 24), 8192, 1)
        self.assertFalse(r.get("too_slow"))
        self.assertEqual(r["variant"].quant, "Q8_0")

    def test_active_params(self):
        self.assertLess(recommend.active_params_b(self.ref), 5)
        dense = load_profile("qwen3-8b")
        self.assertEqual(recommend.active_params_b(dense), dense.n_params_b)


class ScaledProfile(unittest.TestCase):
    def test_architecture_kept_weights_scaled(self):
        ref = load_profile("qwen3-8b")
        a = hf.Variant("r", "Q4_K_M", [], 100)
        b = hf.Variant("r", "Q8_0", [], 200)
        s = hf.scaled_profile(ref, a, b)
        self.assertEqual(s.quant, "Q8_0")
        self.assertEqual(s.kv_bytes_per_token, ref.kv_bytes_per_token)
        self.assertAlmostEqual(s.total_bytes / ref.total_bytes, 2, places=2)
        self.assertEqual(dataclasses.asdict(ref)["n_layers"], s.n_layers)


if __name__ == "__main__":
    unittest.main()
