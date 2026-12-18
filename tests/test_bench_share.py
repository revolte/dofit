import json
import os
import unittest
from unittest import mock

from dofit import bench, cli, hardware, hf


class Shareable(unittest.TestCase):
    def check(self, home, text, want):
        with mock.patch.object(bench.os.path, "expanduser", return_value=home), \
                mock.patch.object(bench.os.path, "realpath", return_value=home):
            self.assertEqual(bench.shareable({"a": [text, 3, None]}), {"a": [want, 3, None]})

    def test_linux_home(self):
        self.check("/home/sara", "/home/sara/bin/llama-server -m /home/sara/m/x.gguf",
                   "~/bin/llama-server -m ~/m/x.gguf")

    def test_windows_home(self):
        self.check(r"C:\Users\Sara B", r"C:\Users\Sara B\llama.cpp\llama-server.exe -m C:/Users/Sara B/x.gguf",
                   r"~\llama.cpp\llama-server.exe -m ~/x.gguf")

    def test_longer_name_is_not_cut(self):
        self.check("/home/sara", "/home/sarah/x.gguf", "/home/sarah/x.gguf")

    def test_machine_has_no_personal_names(self):
        info = bench.machine_info(hardware.manual(16))
        self.assertEqual(set(info), {"cpu", "gpus", "ram_bytes", "os", "dofit"})
        self.assertNotIn(os.path.expanduser("~"), json.dumps(info))


class Models(unittest.TestCase):
    def test_own_downloads_are_found(self):
        self.assertIn(os.path.normpath(hf.MODELS), cli.GGUF_CACHES)

    def test_hf_name_is_downloaded(self):
        with mock.patch.object(hf, "find_variant", return_value="v") as find, \
                mock.patch.object(hf, "download", return_value="/m/x.gguf"):
            self.assertEqual(bench.model_file("hf:a/b:Q8_0"), "/m/x.gguf")
        find.assert_called_once_with("a/b:Q8_0")
