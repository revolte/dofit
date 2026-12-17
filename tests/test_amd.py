"""AMD graphics cards on Linux, read from a fake /sys/class/drm."""
import os
import tempfile
import unittest
from unittest import mock

from dofit import hardware

GiB = 1024 ** 3


class Amd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.drm = self.tmp.name

    def card(self, name, vendor, total=None, used=None, product=None):
        dev = os.path.join(self.drm, name, "device")
        os.makedirs(dev)
        files = {"vendor": vendor, "mem_info_vram_total": total, "mem_info_vram_used": used,
                 "product_name": product}
        for f, v in files.items():
            if v is not None:
                with open(os.path.join(dev, f), "w") as fh:
                    fh.write(f"{v}\n")

    def test_graphics_card(self):
        self.card("card1", "0x1002", 16 * GiB, 1 * GiB, "AMD Radeon RX 7800 XT")
        os.makedirs(os.path.join(self.drm, "card1-DP-1"))      # a screen output, not a card
        g, = hardware._amd_gpus(self.drm)
        self.assertEqual((g.name, g.vram_total, g.vram_free, g.backend),
                         ("AMD Radeon RX 7800 XT", 16 * GiB, 15 * GiB, "amd"))

    def test_without_product_name(self):
        self.card("card0", "0x1002", 8 * GiB, 0)
        self.assertEqual(hardware._amd_gpus(self.drm)[0].name, "AMD Radeon GPU")

    def test_built_in_graphics_and_other_makers_are_left_out(self):
        self.card("card0", "0x1002", 512 * 1024 ** 2, 100)     # a processor's built-in graphics
        self.card("card1", "0x8086", 8 * GiB, 0)               # Intel
        self.card("card2", "0x1002")                           # no memory figures
        self.assertEqual(hardware._amd_gpus(self.drm), [])

    def test_no_drm_folder(self):
        self.assertEqual(hardware._amd_gpus(os.path.join(self.drm, "missing")), [])

    def test_nvidia_comes_first(self):
        nv = hardware.GPU("NVIDIA RTX 4050", 6 * GiB, 5 * GiB, "cuda")
        amd = hardware.GPU("AMD Radeon", 16 * GiB, 16 * GiB, "amd")
        meminfo = {"MemTotal": 32 * GiB, "MemAvailable": 20 * GiB, "MemFree": 10 * GiB}
        with mock.patch.object(hardware.platform, "system", return_value="Linux"), \
                mock.patch.object(hardware, "_linux_meminfo", return_value=meminfo), \
                mock.patch.object(hardware, "physical_cores", return_value=8), \
                mock.patch.object(hardware, "_amd_gpus", return_value=[amd]):
            with mock.patch.object(hardware, "_nvidia_gpus", return_value=[nv]):
                self.assertEqual(hardware.detect().gpus, [nv])
            with mock.patch.object(hardware, "_nvidia_gpus", return_value=[]):
                self.assertEqual(hardware.detect().gpus, [amd])


if __name__ == "__main__":
    unittest.main()
