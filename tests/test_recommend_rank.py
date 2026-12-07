import unittest
from types import SimpleNamespace

from dofit import recommend


def result(repo, params_b, bpw, tok_s=20):
    return {"repo": repo, "bpw": bpw, "profile": SimpleNamespace(n_params_b=params_b),
            "plan": SimpleNamespace(est_tok_s=tok_s)}


class Ranking(unittest.TestCase):
    def test_sources(self):
        self.assertEqual(recommend.source("Qwen/Qwen3-4B-GGUF"), "official")
        self.assertEqual(recommend.source("unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF"), "trusted")
        self.assertEqual(recommend.source("someone/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF"),
                         "modified")
        self.assertEqual(recommend.source("someone/Qwen3-4B-GGUF"), "other")

    def test_windows_report_order(self):
        # The report: an unofficial uncensored IQ1_M upload ranked above Qwen's own model.
        rs = [result("x/Qwen3.8-27B-Abliterated-Uncensored-GGUF", 27, 2.2),
              result("Qwen/Qwen3-4B-GGUF", 4.0, 6.6),
              result("unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", 30.5, 5.0),
              result("someone/Big-70B-GGUF", 70, 4.8)]
        order = [r["repo"] for r in sorted(rs, key=lambda r: recommend.rank_key(r, "size"))]
        self.assertEqual(order, ["unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", "Qwen/Qwen3-4B-GGUF",
                                 "someone/Big-70B-GGUF", "x/Qwen3.8-27B-Abliterated-Uncensored-GGUF"])

    def test_active_params_from_tensor_counts(self):
        p = SimpleNamespace(is_moe=True, n_params_b=30.5, n_expert_params_b=29.0, n_expert=128,
                            n_expert_used=8)
        self.assertAlmostEqual(recommend.active_params_b(p), 30.5 - 29.0 * (1 - 8 / 128))


class SmallModels(unittest.TestCase):
    def test_added_once_and_matching_the_search(self):
        self.assertEqual(recommend.small_models(None, []), recommend.SMALL_MODELS)
        first = recommend.SMALL_MODELS[0]
        self.assertNotIn(first, recommend.small_models(None, [first.lower()]))
        gemma = recommend.small_models("Gemma", [])
        self.assertTrue(gemma and all("gemma" in r for r in gemma))
        self.assertEqual(recommend.small_models("no-such-model", []), [])

    def test_only_from_known_sources(self):
        for r in recommend.SMALL_MODELS:
            self.assertIn(recommend.source(r), ("official", "trusted"))

    def test_only_the_largest_that_run_well_are_kept(self):
        small = [f"unsloth/S{i}-GGUF" for i in range(6)]
        rs = [result(r, i + 1, 5) for i, r in enumerate(small)]
        rs[5]["too_slow"] = True
        popular = result("someone/Tiny-GGUF", 0.5, 5)
        kept = [r["repo"] for r in recommend.keep_small(rs + [popular], small)]
        self.assertEqual(kept, small[2:5] + ["someone/Tiny-GGUF"])


if __name__ == "__main__":
    unittest.main()
