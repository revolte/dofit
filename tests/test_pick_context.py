import unittest
from types import SimpleNamespace as P

from dofit import planner


def plans(table, n_ctx_train=262144):
    """plan_for from {ctx: (tok/s, disk_streaming)}."""
    def plan_for(n):
        s, d = table[n]
        return P(n_ctx=n, est_tok_s=s, disk_streaming=d)
    return plan_for, n_ctx_train


class PickContext(unittest.TestCase):
    def test_grows_while_it_stays_fast(self):
        f, t = plans({8192: (30, False), 16384: (29, False), 32768: (28, False)})
        self.assertEqual(planner.pick_context(f, t)[0], 32768)

    def test_stops_before_a_big_slowdown(self):            # classic dense model, small GPU
        f, t = plans({8192: (23.5, False), 16384: (19.8, False), 32768: (16.3, False)})
        self.assertEqual(planner.pick_context(f, t)[0], 8192)

    def test_stops_before_disk_reads_start(self):
        f, t = plans({8192: (30, False), 16384: (30, True)})
        self.assertEqual(planner.pick_context(f, t)[0], 8192)

    def test_a_model_already_reading_from_disk_is_judged_on_speed(self):
        f, t = plans({8192: (13.5, True), 16384: (13.0, True), 32768: (11.8, True)})
        self.assertEqual(planner.pick_context(f, t)[0], 16384)

    def test_never_beyond_the_models_training_context(self):
        f, t = plans({4096: (30, False)}, n_ctx_train=4096)
        self.assertEqual(planner.pick_context(f, t)[0], 4096)

    def test_asked_size_wins(self):
        f, t = plans({8192: (30, False), 12000: (20, False)})
        self.assertEqual(planner.pick_context(f, t, want=12000)[0], 12000)

    def test_apps_larger_context_is_kept_when_it_fits(self):
        f, t = plans({8192: (23.5, False), 16384: (19.8, False), 65536: (12, False)})
        self.assertEqual(planner.pick_context(f, t, current=65536)[0], 65536)
        f, t = plans({8192: (23.5, False), 16384: (19.8, False), 65536: (12, True)})
        self.assertEqual(planner.pick_context(f, t, current=65536)[0], 8192)


if __name__ == "__main__":
    unittest.main()
