import subprocess, tempfile, os
def run(files, main, timeout=30, mem=2_000_000_000, stdin=None):
    """Run python main inside bwrap: no network, read-only system, only the given files."""
    with tempfile.TemporaryDirectory() as t:
        for n, c in files.items(): open(os.path.join(t, n), "w").write(c)
        cmd = ["bwrap","--unshare-all","--die-with-parent","--ro-bind","/usr","/usr","--symlink","usr/lib","/lib",
               "--symlink","usr/lib64","/lib64","--symlink","usr/bin","/bin","--proc","/proc","--dev","/dev",
               "--tmpfs","/tmp","--ro-bind",t,"/w","--chdir","/w","prlimit",f"--as={mem}",f"--cpu={timeout}",
               "python3","-I","-S",main] if False else \
              ["bwrap","--unshare-all","--die-with-parent","--ro-bind","/usr","/usr","--symlink","usr/lib","/lib",
               "--symlink","usr/lib64","/lib64","--symlink","usr/bin","/bin","--proc","/proc","--dev","/dev",
               "--tmpfs","/tmp","--ro-bind",t,"/w","--chdir","/w","--setenv","PYTHONPATH","/w","prlimit",f"--as={mem}",f"--cpu={timeout}",
               "python3","-S",main]
        try:
            p = subprocess.run(cmd, capture_output=True, timeout=timeout + 10, input=stdin, text=True)
            return p.returncode == 0, p.stdout, p.stderr[-600:]
        except subprocess.TimeoutExpired:
            return False, "", "timeout"
def check_a(task, code):
    return run({"answer.py": code, "t.py": "from answer import *\n" + task["tests"] + "\n"}, "t.py")
