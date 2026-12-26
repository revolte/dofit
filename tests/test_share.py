"""`dofit share` shows everything first, holds no folder, computer or user names, and opens the
browser only on a yes."""
import contextlib
import io
import json
import os
import platform
import tempfile
import unittest
import urllib.parse
from unittest import mock

from dofit import hardware, planner, share

from .test_moe_cache import p16v

HOME = os.path.expanduser("~")
PROBE = {"time": "2026-12-06 18:29:31", "model": "Qwen3 0.6B Instruct", "threads": 6, "best_threads": 6,
         "gpu_bw": 152839849067.634, "cpu_bw": 38779852472.1457, "token_overhead": 0.0004175,
         "state": {"on_ac_power": True, "power_profile": "performance", "battery_left": 80},
         "gpu_raw": [{"bytes": 638083072, "tok_s": 217.75}],
         "cpu_raw": {"sha256-f06e91e18fc7": {"tok_s": 14.4, "bw": 4.9e10}, HOME + "/m/x.gguf": {"bw": 3.5e10}}}


class Share(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.bench = os.path.join(t.name, "bench.jsonl")
        self.hw = p16v()
        self.cpu = mock.patch.object(hardware, "cpu_name", return_value="Test CPU")
        self.cpu.start()
        self.addCleanup(self.cpu.stop)

    def add_bench(self, speed, cpu="Test CPU", **more):
        r = {"model": HOME + "/models/q.gguf", "name": "Qwen3-4B-Q4_K_M", "bytes": 2497222144,
             "time": "2026-12-20 10:00:00", "threads": 6,
             "machine": {"cpu": cpu, "gpus": [g.name for g in self.hw.gpus]},
             "plan": {"ngl": 37, "n_cpu_moe": 0, "n_ctx": 8192, "kv_type": "f16", "moe_cache_mib": 0,
                      "est_tok_s": 55.0, "notes": [HOME + "/secret"]},
             "measured": {"gen_tok_s": speed, "load_s": 3.1, "log_tail": HOME + "/x.log"},
             "extra": "", "state": {"on_ac_power": True}, **more}
        with open(self.bench, "a") as f:
            f.write(json.dumps(r) + "\n")

    def test_no_names_of_people_or_computers(self):
        self.add_bench(57.0)
        self.add_bench(9.0, cpu="Other CPU")
        r = share.report(self.hw, PROBE, share.bench_part(self.hw, self.bench), "llama.cpp 1.2.0")
        text = json.dumps(r)
        for private in (HOME, os.path.basename(HOME), platform.node(), "battery_left", "secret", "log_tail"):
            if private:
                self.assertNotIn(private, text)
        self.assertEqual([b["measured"]["gen_tok_s"] for b in r["bench"]], [57.0])   # this machine only
        self.assertEqual(r["probe"]["date"], "2026-12-06")
        self.assertIn("Test CPU", share.one_line(r))

    def test_link_fills_the_results_form_and_fits(self):
        for i in range(60):
            self.add_bench(50.0 + i)
        r = share.report(self.hw, PROBE, share.bench_part(self.hw, self.bench, keep=60))
        url, kept = share.form_url(r)
        self.assertLessEqual(len(url), share.MAX_URL)
        self.assertLess(kept, 60)
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        self.assertEqual(q["template"], ["results.yml"])
        self.assertIn('"gen_tok_s": 109.0', q["results"][0])     # the newest kept first
        with open(os.path.join(os.path.dirname(__file__), "..", ".github", "ISSUE_TEMPLATE", "results.yml")) as f:
            form = f.read()
        for field in ("machine", "results", "notes"):
            self.assertIn(f"id: {field}", form)

    def run_main(self, *args, entry=PROBE, tty=True, answer="n"):
        out = io.StringIO()
        with mock.patch.object(hardware, "detect", return_value=self.hw), \
                mock.patch.object(planner, "load_calibration", return_value=entry), \
                mock.patch.object(share, "server_version", return_value=""), \
                mock.patch.object(share.sys.stdin, "isatty", return_value=tty), \
                mock.patch("builtins.input", return_value=answer), \
                mock.patch.object(share.webbrowser, "open", return_value=True) as opened, \
                contextlib.redirect_stdout(out):
            code = share.main(["--bench-file", self.bench, *args])
        return code, out.getvalue(), opened

    def test_browser_only_on_a_yes(self):
        code, text, opened = self.run_main()
        self.assertEqual(code, 0)
        self.assertIn("Nothing has been sent", text)
        opened.assert_not_called()
        _, _, opened = self.run_main(answer="y")
        opened.assert_called_once()
        _, text, opened = self.run_main(tty=False)       # no one to ask: the link is printed
        opened.assert_not_called()
        self.assertIn("https://github.com/revolte/dofit/issues/new?", text)
        _, _, opened = self.run_main("--print", answer="y")
        opened.assert_not_called()

    def test_nothing_measured(self):
        code, text, opened = self.run_main(entry=None)
        self.assertEqual(code, 1)
        self.assertIn("dofit probe", text)
        opened.assert_not_called()

    def test_extra_flags_keep_their_patterns_and_lose_folders(self):
        cases = {
            r"-ot blk\.(2[0-9])\.ffn_.*_exps=CPU --no-mmap": r"-ot blk\.(2[0-9])\.ffn_.*_exps=CPU --no-mmap",
            HOME + "/models/q.gguf": "q.gguf",
            "--model-draft=" + HOME + "/d.gguf -fa on": "--model-draft=d.gguf -fa on",
            r"--model-draft C:\Users\Ann Lee\d.gguf -ot exps=CPU": "--model-draft d.gguf -ot exps=CPU",
            r"C:\Users\Ann (work)\x.gguf": "x.gguf",
            "/home/ann+b/x.gguf": "x.gguf",
        }
        for given, shared in cases.items():
            self.assertEqual(share.scrub(given), shared, given)
        self.add_bench(57.0, extra=r"-ot blk\.(1|2)\.ffn_.*_exps=CPU --model-draft " + HOME + "/d.gguf")
        [row] = share.bench_part(self.hw, self.bench)
        self.assertEqual(row["extra"], r"-ot blk\.(1|2)\.ffn_.*_exps=CPU --model-draft d.gguf")


if __name__ == "__main__":
    unittest.main()
