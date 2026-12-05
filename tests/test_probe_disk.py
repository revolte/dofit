import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest import mock

from dofit import planner, probe


class DiskOnly(unittest.TestCase):
    def test_measures_disk_without_llama_server_and_keeps_old_results(self):
        with tempfile.TemporaryDirectory() as d:
            cal = os.path.join(d, "calibration.json")
            with open(cal, "w") as f:
                json.dump({"M": {"gpu_bw": 1.5e11, "disk_bw": 1e9, "time": "old"}}, f)
            with mock.patch.object(planner, "CAL_PATH", cal), \
                    mock.patch.object(probe.hardware, "detect"), \
                    mock.patch.object(probe.hardware, "machine_id", return_value="M"), \
                    mock.patch.object(probe, "find_server", side_effect=SystemExit("install it")), \
                    mock.patch.object(probe, "random_read_file", return_value=None), \
                    mock.patch.object(probe, "disk_read_bw", return_value=(3e9, 1.5e9)):
                with redirect_stdout(StringIO()) as out:
                    self.assertEqual(probe.main([]), 0)
            with open(cal) as f:
                e = json.load(f)["M"]
        self.assertEqual((e["disk_bw"], e["disk_rand_bw"], e["gpu_bw"]), (3e9, 1.5e9, 1.5e11))
        self.assertIn("install it", out.getvalue())


if __name__ == "__main__":
    unittest.main()
