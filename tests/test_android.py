"""Android phones (Termux): detection from a fake /sys and system properties, and plans that
leave the phone enough memory."""
import contextlib
import importlib
import io
import os
import signal
import tempfile
import unittest
from unittest import mock

from dofit import bench, cli, engines, hardware, planner, run

from .helpers import Calibration, load_profile

GiB = 1024 ** 3

# Snapdragon 8 Gen 3: 1 Cortex-X4, 3 + 2 Cortex-A720, 2 Cortex-A520 (small)
SD8G3 = [(0, 0xd80, 2265600), (1, 0xd80, 2265600), (2, 0xd81, 3148800), (3, 0xd81, 3148800),
         (4, 0xd81, 3148800), (5, 0xd81, 2956800), (6, 0xd81, 2956800), (7, 0xd82, 3302400)]
PROPS = {"ro.soc.model": "SM8650", "ro.soc.manufacturer": "QTI",
         "ro.product.manufacturer": "samsung", "ro.product.model": "SM-S928B",
         "ro.build.version.release": "14", "ro.hardware.egl": "adreno"}


def cpuinfo(cpus, implementer=0x41):
    return "\n".join(f"processor\t: {n}\nBogoMIPS\t: 38.40\nCPU implementer\t: {implementer:#x}\n"
                     f"CPU part\t: {part:#x}\n" for n, part, _ in cpus)


class FakePhone(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name

    def write(self, rel, text):
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text + "\n")

    def cpus(self, cpus):
        for n, _, freq in cpus:
            self.write(f"sys/devices/system/cpu/cpu{n}/cpufreq/cpuinfo_max_freq", str(freq))
        self.write("sys/devices/system/cpu/cpufreq/policy0/scaling_governor", "schedutil")


class Detect(FakePhone):
    def test_termux_is_android(self):
        self.assertTrue(hardware.is_android({"TERMUX_VERSION": "0.118.1"}, self.root))
        self.assertTrue(hardware.is_android({"PREFIX": "/data/data/com.termux/files/usr"},
                                            self.root))
        self.write("system/build.prop", "ro.build.version.sdk=34")
        self.assertTrue(hardware.is_android({}, self.root))

    def test_a_computer_is_not(self):
        with mock.patch.object(hardware.sys, "platform", "linux"):
            self.assertFalse(hardware.is_android({"PREFIX": "/usr/local"}, self.root))

    def test_small_cores_from_cpu_parts(self):
        self.cpus(SD8G3)
        cl = hardware.cpu_clusters(self.root, cpuinfo(SD8G3))
        self.assertEqual(hardware.big_little(cl), (6, 2))
        self.assertEqual(cl[0][2], [7])                       # fastest group first
        self.assertEqual(cl[-1], (2265600, True, [0, 1]))     # the small cores last
        # all big cores first, then the fastest four (1 core alone is not worth trying)
        self.assertEqual(hardware.thread_options(cl), [6, 4])

    def test_small_cores_from_clock_without_cpu_parts(self):
        self.cpus(SD8G3)
        cl = hardware.cpu_clusters(self.root, "")
        self.assertEqual(hardware.big_little(cl), (6, 2))

    def test_phone_without_small_cores(self):
        # Snapdragon 8 Elite: 2 + 6 Oryon cores, Qualcomm's own design (not ARM's small ones)
        elite = [(n, 0x1, 4320000 if n >= 6 else 3532800) for n in range(8)]
        self.cpus(elite)
        cl = hardware.cpu_clusters(self.root, cpuinfo(elite, implementer=0x51))
        self.assertEqual(hardware.big_little(cl), (8, 0))
        self.assertEqual(hardware.thread_options(cl), [8, 2])

    def test_unreadable_clocks(self):
        self.assertEqual(hardware.cpu_clusters(self.root, ""), [])
        self.assertEqual(hardware.big_little([]), (0, 0))
        self.assertEqual(hardware.thread_options([]), [])

    def test_chip_names(self):
        self.assertEqual(hardware.soc_name(PROPS.get), "Snapdragon 8 Gen 3 (SM8650)")
        self.assertEqual(hardware.soc_name({"ro.soc.model": "s5e9945",
                                            "ro.soc.manufacturer": "Samsung"}.get),
                         "Samsung s5e9945")
        self.assertEqual(hardware.soc_name({"ro.soc.model": "MT6989",
                                            "ro.soc.manufacturer": "Mediatek"}.get),
                         "Mediatek MT6989")
        # older Android: no ro.soc.*, the kernel's name
        self.assertEqual(hardware.soc_name({}.get, "Hardware\t: Qualcomm Technologies, Inc SM8150"),
                         "Qualcomm Technologies, Inc SM8150")

    def test_gpu_names(self):
        self.assertEqual(hardware.gpu_name({}.get, self.root), "")
        self.assertEqual(hardware.gpu_name({"ro.hardware.egl": "mali"}.get, self.root), "Mali")
        self.write("sys/devices/platform/13000000.mali/gpuinfo", "Mali-G715 10 cores r0p0 0xA867")
        self.assertEqual(hardware.gpu_name({}.get, self.root), "Mali-G715 10 cores")
        self.write("sys/class/kgsl/kgsl-3d0/gpu_model", "Adreno750v2")
        self.assertEqual(hardware.gpu_name({}.get, self.root), "Adreno 750")

    def test_llama_gpu_support(self):
        self.assertEqual(hardware.llama_backends(self.root), [])
        self.write("lib/libggml-opencl.so", "")
        self.write("lib/libggml-cpu.so", "")
        self.assertEqual(hardware.llama_backends(self.root), ["opencl"])
        self.write("bin/libggml-vulkan.so", "")
        self.assertEqual(hardware.llama_backends(self.root), ["vulkan", "opencl"])

    def phone(self, total_gib=11.2, free_gib=3.0):
        self.cpus(SD8G3)
        mi = {"MemTotal": int(total_gib * GiB), "MemAvailable": int(free_gib * GiB),
              "MemFree": GiB, "SwapFree": 4 * GiB}
        with mock.patch.object(hardware, "llama_backends", return_value=["vulkan"]):
            return hardware.detect_android(mi, self.root, PROPS.get, cpuinfo(SD8G3))

    def test_phone(self):
        hw = self.phone()
        ph = hw.phone
        self.assertEqual((ph.device, ph.soc, ph.android, ph.big_cores, ph.little_cores),
                         ("Samsung SM-S928B", "Snapdragon 8 Gen 3 (SM8650)", "14", 6, 2))
        self.assertEqual(ph.gpu, "Adreno")             # no kgsl file in this fake phone
        self.assertEqual(hw.cpu_threads, 6)            # not the small cores
        self.assertEqual(hw.gpus, [])                  # shared memory: plans use the CPU
        # Android closes background apps for the app in front: more than MemAvailable
        self.assertEqual(ph.ram_free_now, 3 * GiB)
        self.assertAlmostEqual(hw.ram_available / GiB, 11.2 * 0.55, places=2)
        self.assertEqual(hw.ram_reserve, int(1.5 * GiB))
        self.assertAlmostEqual(self.phone(total_gib=15).ram_reserve / GiB, 1.8, places=2)

    def test_small_phone_keeps_at_least_1_5_gib(self):
        hw = self.phone(total_gib=3.6, free_gib=2.5)
        self.assertEqual(hw.ram_reserve, int(1.5 * GiB))
        self.assertEqual(hw.ram_available, int(2.5 * GiB))   # more free now than the estimate

    def test_detect_on_a_phone(self):
        meminfo = {"MemTotal": 8 * GiB, "MemAvailable": 2 * GiB}
        with mock.patch.object(hardware, "is_android", return_value=True), \
                mock.patch.object(hardware, "_linux_meminfo", return_value=meminfo), \
                mock.patch.object(hardware, "_nvidia_gpus") as nv, \
                mock.patch.object(hardware, "_getprop", return_value=""):
            hw = hardware.detect()
        nv.assert_not_called()
        self.assertIsNotNone(hw.phone)
        self.assertEqual(hw.ram_available, int(8 * GiB * 0.55))

    def test_computers_unchanged(self):
        with mock.patch.object(hardware, "is_android", return_value=False):
            hw = hardware.detect()
        self.assertIsNone(hw.phone)
        self.assertIsNone(hw.ram_reserve)

    def test_show_hw(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.show_hw(self.phone())
        text = out.getvalue()
        self.assertIn("Phone: Samsung SM-S928B, Android 14 | chip: Snapdragon 8 Gen 3", text)
        self.assertIn("6 big + 2 small (not used)", text)
        self.assertIn("-- -ngl 99", text)


class PhonePlans(unittest.TestCase):
    def test_reserve(self):
        self.assertEqual(planner.ram_reserve(hardware.manual(16)), planner.RAM_RESERVE)
        self.assertEqual(planner.ram_reserve(hardware.manual(8, phone=True)), int(1.5 * GiB))

    def test_phone_leaves_more_free_than_a_computer(self):
        p = load_profile("qwen3-8b")
        pc, _ = planner.make_plan(p, hardware.manual(8), n_ctx=4096)
        phone, _ = planner.make_plan(p, hardware.manual(8, phone=True), n_ctx=4096)
        self.assertFalse(pc.disk_streaming)
        self.assertTrue(phone.disk_streaming)          # 8B at Q4 is too big for an 8 GB phone
        self.assertEqual(phone.ngl, 0)

    def test_small_model_fits_an_8_gb_phone(self):
        p = load_profile("qwen3-4b")
        plan, _ = planner.make_plan(p, hardware.manual(8, phone=True), n_ctx=4096)
        self.assertFalse(plan.disk_streaming)
        self.assertEqual(plan.ngl, 0)
        self.assertIn("-ngl 0", plan.llama_args("m.gguf", 6))

    def test_note_when_apps_must_close_first(self):
        p = load_profile("qwen3-4b")
        hw = hardware.manual(12, phone=True)
        plan, _ = planner.make_plan(p, hw, n_ctx=4096)
        self.assertFalse(any("background apps" in n for n in plan.notes))
        hw.phone.ram_free_now = 1 * GiB
        plan, _ = planner.make_plan(p, hw, n_ctx=4096)
        self.assertTrue(any("background apps" in n for n in plan.notes))


class Run(unittest.TestCase):
    def test_killed_by_android(self):
        phone, pc = hardware.manual(8, phone=True), hardware.manual(8)
        self.assertTrue(run.killed_by_android(-getattr(signal, "SIGKILL", 9), phone))
        self.assertFalse(run.killed_by_android(-getattr(signal, "SIGKILL", 9), pc))
        self.assertFalse(run.killed_by_android(1, phone))

    def test_install_hint(self):
        with mock.patch("dofit.hardware.is_android", return_value=True):
            self.assertIn("pkg install llama-cpp", bench.server_hint())
        with mock.patch("dofit.hardware.is_android", return_value=False):
            self.assertEqual(bench.server_hint(), bench.SERVER_HINT)

    def test_termux_server_folder(self):
        prefix = "/data/data/com.termux/files/usr"
        try:
            with mock.patch.dict(os.environ, {"TERMUX_VERSION": "0.118", "PREFIX": prefix}):
                importlib.reload(engines)
                self.assertIn(os.path.join(prefix, "bin"), engines.LLAMA_DIRS)
        finally:
            importlib.reload(engines)
        self.assertNotIn(os.path.join(prefix, "bin"), engines.LLAMA_DIRS)

    def test_show_a_planned_phone(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.show_hw(hardware.manual(8, phone=True))
        self.assertIn("Phone: Android phone with 8 GB", out.getvalue())
        self.assertIn("for a model", out.getvalue())


class Recommend(unittest.TestCase):
    def test_for_a_phone(self):
        from dofit import recommend
        out = io.StringIO()
        with mock.patch.object(recommend.hf, "search_repos", return_value=[]), \
                mock.patch.object(recommend, "evaluate_repo",
                                  side_effect=lambda r, *a: {"repo": r, "error": "offline"}), \
                contextlib.redirect_stdout(out), Calibration():
            recommend.main(["--ram", "8", "--phone"])
        self.assertIn("for an Android phone with 8 GB RAM", out.getvalue())



class PhoneSpeed(unittest.TestCase):
    """Before `dofit probe`, a phone starts from numbers measured on a phone, not the laptop's
    (which gave Qwen3 0.6B 27 tok/s; measured 58-65 on the Galaxy S24 Ultra)."""

    def estimate(self, name, hw):
        p = load_profile(name)
        return planner.evaluate(p, hw, 0, 0, 8192, "q8_0").est_tok_s

    def test_unprobed_phone_uses_phone_numbers(self):
        hw = hardware.manual(12, phone=True)
        with Calibration():
            planner.use_defaults(hw)
            self.assertIn("phone", planner.CAL["source"])
            # measured in Termux on the S24 Ultra, 2026-12-26: 63.2 and 23.3 tok/s
            for name, measured in (("qwen3-0.6b-q8_0", 63.2), ("qwen3-1.7b-q8_0", 23.3)):
                est = self.estimate(name, hw)
                self.assertAlmostEqual(est / measured, 1, delta=0.1)
                low, high = planner.speed_range(planner.make_plan(load_profile(name), hw, n_ctx=8192)[0])
                self.assertLess(low, measured)
                self.assertGreater(high, measured)

    def test_probe_results_still_win_and_laptops_keep_theirs(self):
        import json
        hw = hardware.manual(12, phone=True)
        mid = hardware.machine_id(hw)
        saved = planner.CAL_PATH
        with Calibration(), tempfile.TemporaryDirectory() as d:
            planner.CAL_PATH = os.path.join(d, "calibration.json")
            try:
                with open(planner.CAL_PATH, "w") as f:
                    json.dump({mid: {"cpu_bw": 30e9}}, f)
                planner.load_calibration(mid, hw)
                self.assertEqual(planner.CAL["cpu_bw"], 30e9)
                self.assertEqual(planner.CAL["cpu_layer_s"], 0.0)   # rest: phone defaults
            finally:
                planner.CAL_PATH = saved
        with Calibration():
            planner.load_calibration("no-such-machine", hardware.manual(16))
            self.assertEqual(planner.CAL["source"], "default (reference laptop)")


class CodeOnAPhone(unittest.TestCase):
    def test_install_hints_use_termux_packages(self):
        from dofit import codecheck
        with mock.patch.object(hardware, "is_android", return_value=True):
            self.assertIn("pkg install clang", codecheck.missing_tool_message("cpp"))
            self.assertIn("pkg install nodejs", codecheck.missing_tool_message("javascript"))
        with mock.patch.object(hardware, "is_android", return_value=False):
            self.assertIn("apt install gcc", codecheck.missing_tool_message("c"))


if __name__ == "__main__":
    unittest.main()
