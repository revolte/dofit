"""The rename modelfit -> dofit (2026-12): old folders, env names and backups still work."""
import os
import tempfile
import unittest
from unittest import mock

from dofit import cli, jan


class Rename(unittest.TestCase):
    def test_moves_only_own_files(self):
        # "~" is HOME on Linux and macOS, USERPROFILE on Windows
        with tempfile.TemporaryDirectory() as home, \
                mock.patch.dict(os.environ, {"HOME": home, "USERPROFILE": home}):
            cfg = os.path.join(home, ".config", "modelfit")
            os.makedirs(os.path.join(cfg, "glossary"))          # pdftranslate's, must stay
            open(os.path.join(cfg, "calibration.json"), "w").close()
            os.makedirs(os.path.join(home, ".cache", "modelfit", "hf"))
            moved = cli.migrate_old_dirs()
            self.assertEqual(len(moved), 2)
            self.assertTrue(os.path.exists(os.path.join(home, ".config", "dofit", "calibration.json")))
            self.assertTrue(os.path.isdir(os.path.join(home, ".cache", "dofit", "hf")))
            self.assertTrue(os.path.isdir(os.path.join(cfg, "glossary")))
            self.assertFalse(os.path.exists(os.path.join(home, ".cache", "modelfit")))  # empty: removed
            self.assertEqual(cli.migrate_old_dirs(), [])

    def test_jan_undo_finds_old_backup(self):
        with tempfile.TemporaryDirectory() as data:
            d = os.path.join(data, "llamacpp", "models", "m")
            os.makedirs(d)
            with open(os.path.join(d, "model.yml"), "w") as f:
                f.write("model_path: /x.gguf\nname: m\nn_cpu_moe: 30\n")
            with open(os.path.join(d, jan.OLD_BACKUP), "w") as f:
                f.write("model_path: /x.gguf\nname: m\n")
            with mock.patch("builtins.print"):
                jan.main(["--jan-data", data, "--undo", "m"])
            with open(os.path.join(d, "model.yml")) as f:
                self.assertNotIn("n_cpu_moe", f.read())
            self.assertFalse(os.path.exists(os.path.join(d, jan.OLD_BACKUP)))


if __name__ == "__main__":
    unittest.main()
