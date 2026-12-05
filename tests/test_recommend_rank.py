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


if __name__ == "__main__":
    unittest.main()
