"""A placement that did not start is not tried again, and measured speeds are shown."""
import contextlib
import io
import json
import os
import socket
import sys
import tempfile
import time
import unittest
from unittest import mock

from dofit import engines, hardware, history, planner, run

from .helpers import MiB, load_profile
from .test_moe_cache import p16v

# A llama-server that runs out of GPU memory when fewer than NEED layers keep their experts in RAM
SERVER = '''#!{py}
import http.server, sys, threading, time
if "--help" in sys.argv:
    print("--n-cpu-moe --fit"); sys.exit(0)
k = int(sys.argv[sys.argv.index("--n-cpu-moe") + 1])
open({log!r}, "a").write(str(k) + "\\n")
if k < {need}:
    print("ggml_backend_cuda: failed to allocate: out of memory"); sys.exit(1)
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{{"status":"ok"}}')
    def log_message(self, *a): pass
s = http.server.HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), H)
threading.Thread(target=s.serve_forever, daemon=True).start()
time.sleep(4)
'''


class Case(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.dir = t.name
        for name, file in (("PLACEMENTS", "placements.json"), ("BENCH", "bench.jsonl")):
            patcher = mock.patch.object(history, name, os.path.join(t.name, "cache", file))
            patcher.start()
            self.addCleanup(patcher.stop)
        os.makedirs(os.path.join(t.name, "cache"))
        self.server = os.path.join(t.name, "llama-server")
        with open(self.server, "w") as f:
            f.write("x")
        self.p, self.hw = load_profile("qwen3.6-35b-a3b-mtp"), p16v()
        self.plan, _ = planner.make_plan(self.p, self.hw)


class Placements(Case):
    def key(self, options=(), plan=None):
        return history.key(self.p, self.hw, plan or self.plan, self.server, list(options))

    def failed_then_started(self):
        smaller = run.back_off(self.p, self.hw, self.plan)
        history.remember(self.key(), self.hw, smaller)
        return smaller

    def recall(self, **kw):
        return history.recall(self.key(**kw), self.p, self.hw, self.plan)

    def test_starts_with_what_worked(self):
        self.assertIsNone(self.recall())
        smaller, c = self.failed_then_started(), self.recall()
        self.assertEqual(history.layout(c), history.layout(smaller))
        self.assertIn("--forget", c.notes[-1])

    def test_not_after_a_change(self):
        self.failed_then_started()
        self.assertIsNone(self.recall(options=["-np", "2"]))
        with mock.patch.object(time, "time", return_value=time.time() + 31 * 86400):
            self.assertIsNone(self.recall())
        self.hw.gpus[0].vram_free += 300 * MiB
        self.assertIsNone(self.recall())

    def test_not_after_a_llama_cpp_update(self):
        lib = os.path.join(self.dir, "libllama.so")
        with open(lib, "w") as f:
            f.write("1")
        self.failed_then_started()
        self.assertIsNotNone(self.recall())
        with open(lib, "w") as f:
            f.write("rebuilt")               # the program itself is the same file
        self.assertIsNone(self.recall())

    def test_forget_and_damaged_file(self):
        self.failed_then_started()
        history.forget(self.key())
        self.assertIsNone(self.recall())
        with open(history.PLACEMENTS, "w") as f:
            f.write("{broken")
        self.assertIsNone(self.recall())
        self.failed_then_started()
        self.assertIsNotNone(self.recall())


class Measured(Case):
    def bench(self, speed, when="2026-12-02 10:00:00", **change):
        r = {"model": "~/m/x.gguf", "name": self.p.name, "bytes": self.p.total_bytes, "time": when,
             "machine": {"cpu": hardware.cpu_name(), "gpus": [g.name for g in self.hw.gpus]},
             "plan": vars(self.plan), "measured": {"gen_tok_s": speed}, "state": {}, "extra": "", **change}
        with open(history.BENCH, "a") as f:
            f.write(json.dumps(r) + "\n")

    def test_newest_of_the_same_layout_and_machine(self):
        self.assertIsNone(history.measured(self.p, self.hw, self.plan))
        self.bench(25.0)
        self.bench(27.2, "2026-12-05 10:00:00")
        self.bench(9.0, state={"on_ac_power": False})
        self.bench(8.0, machine={"cpu": "other", "gpus": []})
        self.bench(7.0, plan={**vars(self.plan), "n_cpu_moe": 1})
        self.bench(6.0, bytes=5)
        with open(history.BENCH, "a") as f:
            f.write("{cut off\n[]\n")
        self.assertEqual(history.measured(self.p, self.hw, self.plan), (27.2, "2026-12-05"))
        self.assertIn("27.2 tok/s", history.measured_line(self.p, self.hw, self.plan))

    def test_not_for_a_machine_given_by_hand(self):
        self.bench(25.0)
        self.hw.manual = True
        self.assertEqual(history.measured_line(self.p, self.hw, self.plan), "")


@unittest.skipIf(os.name == "nt", "the test server is a script")
class WholeRun(Case):
    def test_second_run_does_not_fail_first(self):
        starts = os.path.join(self.dir, "starts")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        plan = run.launch_plan(self.p, self.hw, None, None, False, planner.GPU_RESERVE)
        with open(self.server, "w") as f:
            f.write(SERVER.format(py=sys.executable, log=starts, need=plan.n_cpu_moe + 1))
        os.chmod(self.server, 0o755)
        model = os.path.join(self.dir, "m.gguf")
        open(model, "w").close()

        def go(*more):
            engines._HELP.clear()
            open(starts, "w").close()
            out = io.StringIO()
            with mock.patch.object(hardware, "detect", return_value=self.hw), \
                    mock.patch.object(planner, "load_calibration"), \
                    mock.patch.object(planner, "profile", return_value=self.p), \
                    mock.patch.object(run, "read_gguf"), mock.patch.object(run, "LOG_DIR", self.dir), \
                    mock.patch.object(run.signal, "signal"), contextlib.redirect_stdout(out):
                self.assertEqual(run.main([model, "--server", self.server, "--port", str(port), "--mtp", "off",
                                           *more]), 0, out.getvalue())
            with open(starts) as f:
                return [int(x) for x in f.read().split()], out.getvalue()
        first, _ = go()
        self.assertGreater(len(first), 1)            # ran out of memory, then backed off
        second, text = go()
        self.assertEqual(second, first[-1:])         # straight to the one that worked
        self.assertIn("starting with the placement that worked", text)
        self.assertEqual(go("--forget")[0], first)


if __name__ == "__main__":
    unittest.main()
