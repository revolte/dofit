"""Windows / macOS code paths that can be checked on any OS (system calls mocked)."""
import ctypes
import os
import struct
import tempfile
import unittest
from unittest import mock

from dofit import engines, hardware, pagecache

GiB = 1024 ** 3


def core_record(efficiency_class, relationship=0):
    """One SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX record for a core (48 bytes, one group)."""
    body = struct.pack("<BB20sH", 0, efficiency_class, b"\0" * 20, 1) + b"\0" * 16
    return struct.pack("<II", relationship, 8 + len(body)) + body


class Windows(unittest.TestCase):
    def test_memory_status_layout(self):
        self.assertEqual(ctypes.sizeof(hardware._MEMORYSTATUSEX), 64)   # as in the Windows SDK

    def test_hybrid_cores(self):
        raw = b"".join(core_record(1) for _ in range(6)) + b"".join(core_record(0) for _ in range(8))
        self.assertEqual(hardware.parse_core_records(raw), [1] * 6 + [0] * 8)
        with mock.patch.object(hardware.platform, "system", return_value="Windows"), \
                mock.patch.object(hardware, "_windows_cores",
                                  return_value=hardware.parse_core_records(raw)):
            self.assertEqual(hardware.physical_cores(), 14)
            self.assertEqual(hardware.performance_cores(), 6)

    def test_cpu_that_is_not_hybrid(self):
        raw = b"".join(core_record(0) for _ in range(8))
        with mock.patch.object(hardware.platform, "system", return_value="Windows"), \
                mock.patch.object(hardware, "_windows_cores",
                                  return_value=hardware.parse_core_records(raw)):
            self.assertEqual(hardware.physical_cores(), 8)
            self.assertIsNone(hardware.performance_cores())

    def test_other_records_are_skipped(self):
        raw = core_record(1) + core_record(0, relationship=2) + core_record(0)
        self.assertEqual(hardware.parse_core_records(raw), [1, 0])
        self.assertEqual(hardware.parse_core_records(b""), [])

    def test_detect_uses_windows_memory(self):
        with mock.patch.object(hardware.platform, "system", return_value="Windows"), \
                mock.patch.object(hardware, "_windows_memory",
                                  return_value=(32 * GiB, 20 * GiB, 4 * GiB)), \
                mock.patch.object(hardware, "_windows_cores", return_value=[0] * 8), \
                mock.patch.object(hardware, "_nvidia_gpus", return_value=[]):
            hw = hardware.detect()
        self.assertEqual((hw.ram_total, hw.ram_available, hw.swap_free, hw.cpu_threads),
                         (32 * GiB, 20 * GiB, 4 * GiB, 8))

    def test_server_exe_name_is_found(self):
        with tempfile.TemporaryDirectory() as d:
            exe = os.path.join(d, "llama-server.exe")
            with open(exe, "w") as f:
                f.write("")
            os.chmod(exe, 0o755)
            with mock.patch.object(engines, "SERVER_EXE", "llama-server.exe"), \
                    mock.patch.object(engines, "LLAMA_DIRS", [d]), \
                    mock.patch.object(engines, "IK_DIRS", []), mock.patch.object(engines, "DOLLAMA_DIRS", []), \
                    mock.patch.object(engines.shutil, "which", return_value=None), \
                    mock.patch.dict(os.environ, {}, clear=False), \
                    mock.patch.object(engines, "kind_of", return_value="llama.cpp"):
                os.environ.pop("DOFIT_LLAMA_SERVER", None)
                os.environ.pop("DOFIT_IK_SERVER", None)
                self.assertEqual(engines.find_engines(), [("llama.cpp", exe)])


class UncachedReads(unittest.TestCase):
    def test_reads_the_whole_file_at_aligned_offsets(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.bin")
            with open(path, "wb") as f:
                f.write(os.urandom(3 * pagecache.ALIGN))
            with pagecache.UncachedFile(path) as f:
                self.assertEqual(f.read_at(pagecache.ALIGN, 0), pagecache.ALIGN)
                self.assertEqual(f.read_at(2 * pagecache.ALIGN, pagecache.ALIGN),
                                 2 * pagecache.ALIGN)
                self.assertEqual(f.read_at(pagecache.ALIGN, 3 * pagecache.ALIGN), 0)  # EOF

    def test_evict_says_whether_it_could(self):
        with tempfile.NamedTemporaryFile() as f:
            self.assertEqual(pagecache.evict(f.name), hasattr(os, "posix_fadvise"))


if __name__ == "__main__":
    unittest.main()
