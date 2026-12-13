"""`dofit gui --shortcut`: app-menu entries on Linux and Windows, written to a temp folder."""
import os
import subprocess
import tempfile
import unittest
from unittest import mock

from dofit import shortcut


class Linux(unittest.TestCase):
    def test_add_and_remove(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(shortcut.shutil, "which", return_value=None):
            entry = shortcut.add_linux(d, ["/opt/my env/bin/dofit-gui"])
            self.assertEqual(entry, os.path.join(d, "applications", "dofit.desktop"))
            with open(entry, encoding="utf-8") as f:
                text = f.read()
            self.assertIn('Exec="/opt/my env/bin/dofit-gui"\n', text)
            self.assertIn("Icon=dofit\n", text)
            self.assertIn(f"StartupWMClass={shortcut.WM_CLASS}\n", text)
            self.assertIn("Terminal=false\n", text)
            icon = os.path.join(d, "icons", "hicolor", "scalable", "apps", "dofit.svg")
            with open(icon, encoding="utf-8") as f:
                self.assertTrue(f.read().startswith("<svg"))
            self.assertEqual(len(shortcut.remove_linux(d)), 2)
            self.assertFalse(os.path.exists(entry) or os.path.exists(icon))
            self.assertEqual(shortcut.remove_linux(d), [])

    def test_exec_quoting(self):
        q = shortcut.exec_quote
        self.assertEqual(q("/usr/bin/dofit-gui"), "/usr/bin/dofit-gui")
        self.assertEqual(q("/home/a b/x"), '"/home/a b/x"')
        self.assertEqual(q('/x/$HOME"`'), r'"/x/\\$HOME\\"\\`"')
        self.assertEqual(q("100%"), '"100%%"')
        self.assertEqual(q(""), '""')

    def test_fallback_runs_this_python(self):
        with mock.patch.object(shortcut.os.path, "isfile", return_value=False), \
                mock.patch.object(shortcut.shutil, "which", return_value=None):
            cmd = shortcut.launcher()
        self.assertEqual(cmd[1:], ["-m", "dofit", "gui"])


class Windows(unittest.TestCase):
    def test_powershell_gets_paths_as_env(self):
        calls = []

        def run(cmd, **kw):
            calls.append((cmd, kw["env"]))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.dict(os.environ, {"APPDATA": d}):
            evil = r"C:\Users\O'Neil $x\Scripts\pythonw.exe"
            lnk = shortcut.add_windows([evil, "-m", "dofit", "gui"], run=run)
        self.assertTrue(lnk.endswith(os.path.join("Start Menu", "Programs", "Dofit.lnk")))
        cmd, env = calls[0]
        self.assertEqual(cmd[0], "powershell")
        self.assertNotIn(evil, cmd[-1])                 # never pasted into the script
        self.assertEqual(env["DOFIT_TARGET"], evil)
        self.assertEqual(env["DOFIT_ARGS"], "-m dofit gui")

    def test_powershell_failure(self):
        def run(cmd, **kw):
            return subprocess.CompletedProcess(cmd, 1, "", "COM error")
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"APPDATA": d}):
            with self.assertRaisesRegex(OSError, "COM error"):
                shortcut.add_windows(["x.exe"], run=run)


class WindowIcon(unittest.TestCase):
    def test_pngs_are_square_rgba_of_their_size(self):
        import base64
        import struct
        from dofit.icon import PNG
        self.assertIn(16, PNG)
        self.assertIn(256, PNG)
        for size, data in PNG.items():
            raw = base64.b64decode(data)
            self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
            w, h, depth, color = struct.unpack(">IIBB", raw[16:26])
            self.assertEqual((w, h, depth, color), (size, size, 8, 6))   # 8-bit RGBA


class Other(unittest.TestCase):
    def test_macos_says_not_yet(self):
        with mock.patch.object(shortcut.platform, "system", return_value="Darwin"):
            with self.assertRaisesRegex(OSError, "not supported on Darwin"):
                shortcut.add()


if __name__ == "__main__":
    unittest.main()
