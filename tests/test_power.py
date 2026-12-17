import unittest
from unittest import mock

from dofit import hardware


class PowerState(unittest.TestCase):
    def test_gpu_held_below_its_usual_power_is_reported(self):
        # Windows test PC: RTX 4050 capped at 20 W in the laptop's power-saving mode
        w = hardware.speed_warnings({"on_ac_power": True, "gpu_power_w": 20.0,
                                     "gpu_default_power_w": 80.0})
        self.assertEqual(len(w), 1)
        self.assertIn("20 W of its usual 80 W", w[0])

    def test_normal_state_has_no_warnings(self):
        self.assertEqual(hardware.speed_warnings({"on_ac_power": True, "power_profile": "balanced",
                                                  "gpu_power_w": 35.0, "gpu_default_power_w": 35.0}), [])

    def test_battery_and_low_power_profile(self):
        w = hardware.speed_warnings({"on_ac_power": False, "power_profile": "low-power"})
        self.assertEqual(len(w), 2)

    def test_calibration_state_mismatch(self):
        self.assertEqual(hardware.state_differs({"gpu_power_w": 20.0}, {"gpu_power_w": 80.0}),
                         ["calibrated with the GPU at 20 W, now 80 W"])
        self.assertEqual(hardware.state_differs({}, {"gpu_power_w": 80.0}), [])
        self.assertTrue(hardware.state_differs({"on_ac_power": True}, {"on_ac_power": False}))

    def test_reads_nvidia_power_limits(self):
        out = mock.Mock(stdout="20.00 W, 80.00 W, 115.00 W\n")
        with mock.patch("shutil.which", return_value="nvidia-smi"), \
                mock.patch("subprocess.run", return_value=out):
            self.assertEqual(hardware.gpu_power(),
                             {"limit_w": 20.0, "default_w": 80.0, "max_w": 115.0})
        na = mock.Mock(stdout="[N/A], [N/A], [N/A]\n")
        with mock.patch("shutil.which", return_value="nvidia-smi"), \
                mock.patch("subprocess.run", return_value=na):
            self.assertFalse(hardware.speed_warnings(
                {"gpu_power_w": hardware.gpu_power().get("limit_w")}))


class NvidiaMemory(unittest.TestCase):
    def gpus(self, stdout):
        with mock.patch("shutil.which", return_value="nvidia-smi"), \
                mock.patch("subprocess.run", return_value=mock.Mock(stdout=stdout)):
            return hardware._nvidia_gpus()

    def test_reads_gpu_memory(self):
        g, = self.gpus("NVIDIA GeForce RTX 4050 Laptop GPU, 6141, 5800\n")
        self.assertEqual((g.name, g.vram_total, g.vram_free),
                         ("NVIDIA GeForce RTX 4050 Laptop GPU", 6141 * 1024 ** 2, 5800 * 1024 ** 2))

    def test_gpu_without_its_own_memory_is_skipped(self):
        # GPUs that share system RAM answer [N/A]: this stopped `dofit hw` with a traceback
        self.assertEqual(self.gpus("NVIDIA GB10, [N/A], [N/A]\n"), [])


if __name__ == "__main__":
    unittest.main()
