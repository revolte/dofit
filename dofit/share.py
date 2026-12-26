"""`dofit share`: send this machine's measured speeds to Dofit's GitHub, so estimates improve
for machines like it (as the phone defaults came from one Galaxy S24 Ultra's probe).

Nothing is sent by Dofit itself. The report is shown in full first; on a yes, the browser opens
GitHub's "My machine's results" form with it filled in, and the user posts it (or not) there.
The report holds the hardware (CPU, GPUs, RAM, OS), `dofit probe`'s speeds and `dofit bench`'s
results for this machine, with model names but no folder, computer or user names.
"""
import argparse
import json
import os
import platform
import re
import subprocess
import sys
import urllib.parse
import webbrowser

from . import __version__, engines, hardware, planner

GiB = 1024 ** 3
FORM = "https://github.com/revolte/dofit/issues/new"
MAX_URL = 7500           # browsers and GitHub take ~8000 characters
BENCH = os.path.normpath(os.path.expanduser("~/.cache/dofit/bench.jsonl"))
PROBE_KEYS = ("threads", "best_threads", "gpu_bw", "cpu_bw", "cpu_attn_bw", "cpu_layer_s", "moe_cpu_layer_s",
              "token_overhead", "disk_bw", "disk_rand_bw", "cpu_spread", "noise")
STATE_KEYS = ("on_ac_power", "power_profile", "gpu_power_w", "gpu_default_power_w")


def _round(x):
    return float(f"{x:.4g}") if isinstance(x, float) else x


SEP = re.compile(r"[\\/]")
ROOT = re.compile(r"^(?:[A-Za-z]:[\\/]|[\\/~]|\.\.?[\\/])")      # C:\ / ~ ./ ../
# characters of a llama-server tensor pattern (-ot "blk\.(1|2)\.ffn_.*_exps=CPU")
PATTERN = re.compile(r"[()\[\]*+?|^${}]")
PATTERN_FLAGS = {"-ot", "--override-tensor"}


def _last_part(s):
    return SEP.split(s.rstrip("\\/"))[-1]


def _scrub_text(s):
    """Flags keep their words and tensor patterns; each path keeps only its last part. A path with
    spaces in a folder name ("C:\\Users\\Ann Lee\\m.gguf") is split at the spaces, so its words are
    taken together up to the next flag, and only the file name is kept."""
    words, out, i = s.split(" "), [], 0
    while i < len(words):
        w = words[i]
        pattern = (i and words[i - 1] in PATTERN_FLAGS) or (PATTERN.search(w) and not ROOT.match(w))
        if not SEP.search(w) or pattern:
            out.append(w)
            i += 1
            continue
        key, eq, path = ("", "", w)
        if "=" in w and not SEP.search(w.split("=", 1)[0]):
            key, eq, path = w.partition("=")
        j = i + 1
        while j < len(words) and not words[j].startswith("-"):
            if SEP.search(words[j]):
                path = words[j]
            j += 1
        out.append(f"{key}{eq}{_last_part(path)}")
        i = j
    return " ".join(out)


def scrub(x):
    """No folder names (they show the user's name): keep only the last part of anything path-like."""
    if isinstance(x, dict):
        return {k: scrub(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [scrub(v) for v in x]
    if isinstance(x, str) and SEP.search(x):
        return _scrub_text(x)
    return _round(x)


def machine(hw):
    m = {"dofit": __version__, "os": f"{platform.system()} {platform.release()}",
         "cpu": hardware.cpu_name(), "threads": hw.cpu_threads, "ram_gb": round(hw.ram_total / GiB),
         "gpus": [{"name": g.name, "vram_gb": round(g.vram_total / GiB, 1), "backend": g.backend} for g in hw.gpus]}
    try:
        m["physical_cores"] = hardware.physical_cores()
    except Exception:       # not every system tells
        pass
    if hw.phone:
        ph = hw.phone
        m["phone"] = {"device": ph.device, "soc": ph.soc, "android": ph.android,
                      "big_cores": ph.big_cores, "little_cores": ph.little_cores}
    return m


def probe_part(entry):
    """`dofit probe`'s saved numbers for this machine (not its model file names)."""
    if not entry:
        return None
    out = {"date": str(entry.get("time", ""))[:10]}
    out.update({k: _round(entry[k]) for k in PROBE_KEYS if entry.get(k) is not None})
    st = entry.get("state") or {}
    if any(k in st for k in STATE_KEYS):
        out["state"] = {k: st[k] for k in STATE_KEYS if k in st}
    if entry.get("gpu_raw"):
        out["gpu_raw"] = [{"bytes": r.get("bytes"), "tok_s": _round(r.get("tok_s"))} for r in entry["gpu_raw"]]
    if isinstance(entry.get("cpu_raw"), dict):
        out["cpu_raw"] = [{k: _round(v[k]) for k in ("tok_s", "bw") if k in v} for v in entry["cpu_raw"].values()]
    return out


def bench_part(hw, path=BENCH, keep=20):
    """This machine's `dofit bench` results, newest first."""
    here = [hardware.cpu_name(), [g.name for g in hw.gpus]]
    rows = []
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return rows
    for line in reversed(lines):
        try:
            r = json.loads(line)
            m, pl, ms = r["machine"], r["plan"], r["measured"]
            if [m.get("cpu"), m.get("gpus")] != here or not ms.get("gen_tok_s"):
                continue
            rows.append(scrub({
                "model": r.get("name") or planner.model_name(r["model"]), "bytes": r.get("bytes"),
                "date": str(r.get("time", ""))[:10], "threads": r.get("threads"),
                "plan": {k: pl.get(k) for k in ("ngl", "n_cpu_moe", "n_ctx", "kv_type", "moe_cache_mib")},
                "predicted_tok_s": pl.get("est_tok_s"),
                "measured": {k: ms[k] for k in ("gen_tok_s", "long_gen_tok_s", "prompt_tok_s", "load_s") if k in ms},
                "extra": r.get("extra") or "",
                "state": {k: (r.get("state") or {}).get(k) for k in STATE_KEYS if k in (r.get("state") or {})}}))
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        if len(rows) >= keep:
            break
    return rows


def server_version():
    """'1.2.0-dev (build 13501, commit 6f39032)' of the llama-server Dofit would use, or ''."""
    found = engines.find_engines()
    if not found:
        return ""
    kind, path = found[0]
    try:
        out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=15)
        text = out.stdout + out.stderr
    except (OSError, subprocess.SubprocessError):
        return ""
    m = re.search(r"version:\s*(.+)", text)
    return f"{kind} {m.group(1).strip()}" if m else kind


def report(hw, entry, bench_rows, server=""):
    r = {"machine": machine(hw)}
    if server:
        r["machine"]["llama_server"] = server
    if entry:
        r["probe"] = probe_part(entry)
    if bench_rows:
        r["bench"] = bench_rows
    return r


def one_line(r):
    m = r["machine"]
    gpus = ", ".join(f"{g['name']} {g['vram_gb']} GB" for g in m["gpus"]) or "no GPU"
    head = f"{m['phone']['device']} ({m['phone']['soc']}), " if m.get("phone") else ""
    return f"Dofit {m['dofit']}, {m['os']}, {head}{m['cpu']}, {m['ram_gb']} GB RAM, {gpus}"


def form_url(r):
    """The filled-in GitHub form, with fewer bench rows if the link would be too long (or None)."""
    r = dict(r)
    rows = list(r.get("bench", []))
    while True:
        if rows:
            r["bench"] = rows
        else:
            r.pop("bench", None)
        body = "```json\n" + json.dumps(r, indent=1) + "\n```"
        q = urllib.parse.urlencode({"template": "results.yml", "title": f"Results: {one_line(r)}"[:200],
                                    "machine": one_line(r), "results": body,
                                    "notes": "Sent with `dofit share`."})
        url = f"{FORM}?{q}"
        if len(url) <= MAX_URL:
            return url, len(rows)
        if not rows:
            return None, 0
        rows = rows[:-1]


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="dofit share",
        description="Share this machine's measured speeds on Dofit's GitHub, so estimates improve for "
                    "machines like it. Shows everything first; you post it yourself in the browser.")
    ap.add_argument("--print", action="store_true", dest="print_only",
                    help="only print the report (to paste somewhere else)")
    ap.add_argument("--yes", action="store_true", help="open the browser without asking")
    ap.add_argument("--bench-file", default=BENCH, help="dofit bench results (default %(default)s)")
    a = ap.parse_args(argv)

    hw = hardware.detect()
    entry = planner.load_calibration(hardware.machine_id(hw), hw)
    rows = bench_part(hw, a.bench_file)
    if not entry and not rows:
        print("dofit share: nothing measured on this machine yet. Run `dofit probe` first (about 70 s), "
              "then `dofit share`.")
        return 1
    r = report(hw, entry, rows, server_version())
    print("This is everything that would be shared (no folder, computer or user names):\n")
    print(one_line(r))
    print(json.dumps(r, indent=1))
    if a.print_only:
        return 0
    url, kept = form_url(r)
    if url is None:
        print("\nToo much for a link: run `dofit share --print` and paste the report into a new issue at "
              f"{FORM}?template=results.yml")
        return 1
    if kept < len(rows):
        print(f"\n(The link holds the newest {kept} of {len(rows)} bench results.)")
    print("\nNothing has been sent. On a yes, your browser opens Dofit's GitHub with this filled in, "
          "and you post it there yourself (a GitHub account is needed).")
    if not a.yes:
        if not sys.stdin.isatty():
            print(f"Open this link to post it:\n{url}")
            return 0
        try:
            ok = input("Open it in the browser? [y/N] ").strip().lower() in ("y", "yes")
        except EOFError:
            ok = False
        if not ok:
            print("Not opened.")
            return 0
    if not webbrowser.open(url):
        print(f"Could not open a browser. Open this link to post it:\n{url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
