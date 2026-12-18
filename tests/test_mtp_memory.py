"""The MTP layer's real size is set aside, and MTP is off when experts stream from disk."""
import unittest

from dofit import hardware, planner, run

GB, MiB = 10 ** 9, 1024 ** 2


def moe(total, nextn_bytes, layers=48):
    per = total // layers
    return planner.ModelProfile(
        "m", "qwen35moe", layers, 122.0, "Q3_K", 32768, 150000, 3072, 3072, [per] * layers,
        [per * 95 // 100] * layers, GB // 2, GB // 2, False, [2048] * layers, [False] * layers,
        n_expert=256, n_expert_used=8, n_nextn=1, nextn_bytes=nextn_bytes)


class MtpMemory(unittest.TestCase):
    def hw(self, ram):
        return hardware.Hardware(int(ram * 1.1), ram, 0, 6,
                                 [hardware.GPU("x", 8 * GB, 8 * GB, "cuda")])

    def gpu(self, nextn_bytes):
        p = moe(18 * GB, nextn_bytes)
        return run.launch_plan(p, self.hw(64 * GB), 8192, None, True, 300 * MiB).gpu_bytes

    def test_real_size_is_reserved(self):
        free = 8 * GB - 300 * MiB - run.mtp_moe_buffers(3072)
        self.assertLessEqual(self.gpu(2500 * MiB), free - 2500 * MiB)
        self.assertGreater(self.gpu(0), self.gpu(2500 * MiB))     # unknown: an average layer

    def test_off_only_when_experts_stream(self):
        p = moe(57 * GB, 2500 * MiB)
        for ram, slows in ((28 * GB, True), (90 * GB, False)):
            plan = run.launch_plan(p, self.hw(ram), 8192, None, True, 300 * MiB)
            self.assertEqual(run.mtp_slows(p, plan), slows)


if __name__ == "__main__":
    unittest.main()
