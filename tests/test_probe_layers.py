import unittest
from types import SimpleNamespace
from unittest import mock

from dofit import probe

GBW, OV = 153e9, 0.3e-3
# P16v, 2026-12-06: (model, CPU layers, CPU GB, GPU GB, ms per token)
RUNS = [(0, 29, 0.633, 0.0, 20.14), (0, 15, 0.251, 0.383, 11.52), (0, 22, 0.368, 0.266, 14.27),
        (1, 37, 3.300, 0.0, 98.78), (1, 19, 1.573, 1.727, 57.22), (1, 28, 2.319, 0.982, 75.93)]


def rows(runs, single=False):
    return [(0 if single else m, OV + rg * 1e9 / GBW, n, rc * 1e9, t * 1e-3)
            for m, n, rc, rg, t in runs]


class FitCpu(unittest.TestCase):
    def test_two_models_give_one_layer_cost_and_a_bandwidth_each(self):
        x, bws, fitted = probe.fit_cpu(rows(RUNS), 2)
        self.assertTrue(fitted)
        self.assertAlmostEqual(x * 1e3, 0.18, delta=0.03)
        self.assertAlmostEqual(bws[0] / 1e9, 43, delta=3)
        self.assertAlmostEqual(bws[1] / 1e9, 36, delta=3)

    def test_inseparable_runs_keep_the_default_cost(self):
        x, bws, fitted = probe.fit_cpu(rows(RUNS[3:5], single=True), 1)
        self.assertFalse(fitted)
        self.assertTrue(5e9 < bws[0] < 500e9)

    def test_cpu_only_runs_alone_keep_the_default_cost(self):
        x, bws, fitted = probe.fit_cpu(rows([RUNS[0], RUNS[3]]), 2)
        self.assertFalse(fitted)

    def test_phone_two_models_of_one_format_give_the_layer_cost(self):
        # Galaxy S24 Ultra in Termux, 2026-12-26: Qwen3 0.6B and 1.7B Q8_0, CPU only, both
        # 28 layers (+ output), 63.2 and 23.3 tok/s, 3.32 ms of fixed time per token
        phone = [(0, 3.32e-3, 29, 0.633e9, 1 / 63.2), (1, 3.32e-3, 29, 1.828e9, 1 / 23.3)]
        x, bws, fitted = probe.fit_cpu(phone, 2, same_format=True)
        self.assertTrue(fitted)
        self.assertLess(x, 0.05e-3)
        self.assertTrue(all(42e9 < b < 55e9 for b in bws))
        # different formats read at different speeds per byte: no shared-speed fit
        self.assertFalse(probe.fit_cpu(phone, 2)[2])

    def test_fallback_never_gives_an_impossible_bandwidth(self):
        # a tiny model whose whole CPU time is less than the default cost x layers
        tiny = [(0, 29, 0.633, 0.0, 12.0)]
        x, bws, fitted = probe.fit_cpu(rows(tiny), 1)
        self.assertFalse(fitted)
        self.assertLess(x * 29, 0.5 * 12e-3 + 1e-9)
        self.assertTrue(5e9 < bws[0] < 500e9)


class DistinctModels(unittest.TestCase):
    def test_a_second_copy_of_the_same_model_does_not_count(self):
        small = SimpleNamespace(total_bytes=639e6, n_layers=28)
        copy = SimpleNamespace(total_bytes=640e6, n_layers=28)
        big = SimpleNamespace(total_bytes=2.5e9, n_layers=36)
        found = [(copy.total_bytes, "ollama/blob", copy), (big.total_bytes, "4b.gguf", big)]
        with mock.patch.object(probe, "local_dense_models", return_value=found):
            self.assertEqual([b for b, _ in probe.distinct_dense("dofit/0.6b.gguf", small)],
                             ["4b.gguf"])


if __name__ == "__main__":
    unittest.main()
