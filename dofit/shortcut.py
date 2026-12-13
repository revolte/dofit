"""A shortcut to the Dofit window in the system's app menu.

  dofit gui --shortcut          add it (Linux: Show Apps / app menu; Windows: Start menu)
  dofit gui --remove-shortcut   take it away

Linux: a dofit.desktop file and an icon in ~/.local/share (or $XDG_DATA_HOME), as the
freedesktop.org standards that GNOME, KDE, Xfce, ... follow ask. Windows: Dofit.lnk in the
user's Start menu, made by PowerShell. Nothing needs administrator rights.
"""
import os
import platform
import shutil
import subprocess
import sys
import sysconfig

WM_CLASS = "Dofit"            # gui.py names its window class so; docks match it to the launcher
ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">
  <defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="#3b82f6"/><stop offset="1" stop-color="#7c3aed"/></linearGradient></defs>
  <rect x="8" y="8" width="112" height="112" rx="26" fill="url(#g)"/>
  <g fill="none" stroke="#fff" stroke-width="6" stroke-linecap="round">
    <rect x="34" y="34" width="60" height="60" rx="10"/>
    <path d="M50 22v12M64 22v12M78 22v12M50 94v12M64 94v12M78 94v12M22 50h12M22 64h12M22 78h12M94 50h12M94 64h12M94 78h12"/>
  </g>
  <path d="M52 50h10a14 14 0 0 1 0 28H52z" fill="#fff"/>
</svg>
"""


def launcher():
    """Command that opens the window: the installed dofit-gui launcher, or failing that
    this Python running `-m dofit gui`."""
    name = "dofit-gui.exe" if os.name == "nt" else "dofit-gui"
    dirs = [os.path.dirname(sys.executable)]                 # venv / pipx: next to python
    for scheme in (None, f"{os.name}_user"):                 # system and pip --user installs
        try:
            dirs.append(sysconfig.get_path("scripts", scheme) if scheme else
                        sysconfig.get_path("scripts"))
        except KeyError:
            pass
    for d in dirs:
        path = os.path.join(d, name)
        if d and os.path.isfile(path):
            return [path]
    found = shutil.which("dofit-gui")
    if found:
        return [found]
    py = sys.executable
    if os.name == "nt" and py.lower().endswith("python.exe"):
        w = py[:-len("python.exe")] + "pythonw.exe"         # no console window
        if os.path.isfile(w):
            py = w
    return [py, "-m", "dofit", "gui"]


# ------------------------------------------------------------------ Linux --

def data_home():
    return os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")


def desktop_paths(base=None):
    base = base or data_home()
    return (os.path.join(base, "applications", "dofit.desktop"),
            os.path.join(base, "icons", "hicolor", "scalable", "apps", "dofit.svg"))


def exec_quote(arg):
    """One argument of a .desktop Exec line (Desktop Entry spec: quoting, then the general
    string escaping that doubles backslashes)."""
    if arg and not any(c in arg for c in ' \t\n"\'\\><~|&;$*?#()`%='):
        return arg
    inner = "".join("\\" + c if c in '"`$\\' else c for c in arg).replace("%", "%%")
    return '"' + inner.replace("\\", "\\\\") + '"'


def desktop_entry(cmd):
    return "\n".join([
        "[Desktop Entry]",
        "Type=Application",
        "Name=Dofit",
        "GenericName=AI chat",
        "Comment=Run AI models on this PC, or chat with Claude, ChatGPT, Gemini and others",
        "Exec=" + " ".join(exec_quote(a) for a in cmd),
        "Icon=dofit",
        "Terminal=false",
        "Categories=Utility;",
        "Keywords=AI;LLM;chat;llama;GGUF;Claude;ChatGPT;Gemini;",
        f"StartupWMClass={WM_CLASS}",
        ""])


def _refresh_linux_menus(base):
    """Ask the desktop to notice the change now (optional tools: fine if missing)."""
    for cmd in (["update-desktop-database", "-q", os.path.join(base, "applications")],
                ["gtk-update-icon-cache", "-q", "-t", os.path.join(base, "icons", "hicolor")]):
        if shutil.which(cmd[0]):
            subprocess.run(cmd, capture_output=True)


def add_linux(base=None, cmd=None):
    base = base or data_home()
    entry, icon = desktop_paths(base)
    for path, text in ((icon, ICON_SVG), (entry, desktop_entry(cmd or launcher()))):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    _refresh_linux_menus(base)
    return entry


def remove_linux(base=None):
    base = base or data_home()
    removed = []
    for path in desktop_paths(base):
        try:
            os.remove(path)
            removed.append(path)
        except FileNotFoundError:
            pass
    _refresh_linux_menus(base)
    return removed


# ---------------------------------------------------------------- Windows --

def start_menu_path():
    appdata = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Roaming")
    return os.path.join(appdata, "Microsoft", "Windows", "Start Menu", "Programs", "Dofit.lnk")


# Paths reach PowerShell as environment variables, never pasted into the script: a user
# name with a quote or $ in it cannot change what the script does.
PS_SCRIPT = ("$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:DOFIT_LNK); "
             "$s.TargetPath = $env:DOFIT_TARGET; $s.Arguments = $env:DOFIT_ARGS; "
             "$s.WorkingDirectory = $env:USERPROFILE; "
             "$s.Description = 'Run AI models on this PC, or chat with a cloud AI'; $s.Save()")


def add_windows(cmd=None, run=subprocess.run):
    cmd = cmd or launcher()
    lnk = start_menu_path()
    os.makedirs(os.path.dirname(lnk), exist_ok=True)
    env = dict(os.environ, DOFIT_LNK=lnk, DOFIT_TARGET=cmd[0],
               DOFIT_ARGS=subprocess.list2cmdline(cmd[1:]))
    r = run(["powershell", "-NoProfile", "-NonInteractive", "-Command", PS_SCRIPT],
            env=env, capture_output=True, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode != 0:
        raise OSError(f"PowerShell could not make the shortcut: {(r.stderr or r.stdout).strip()}")
    return lnk


def remove_windows():
    try:
        os.remove(start_menu_path())
        return [start_menu_path()]
    except FileNotFoundError:
        return []


# ------------------------------------------------------------------ both --

def add():
    """Add the shortcut; returns a sentence saying where to find it."""
    system = platform.system()
    if system == "Windows":
        add_windows()
        return "Dofit is now in the Start menu."
    if system == "Linux":
        path = add_linux()
        return (f"Dofit is now in your app menu (Show Apps), from {path}. "
                f"Right-click it there to pin it to the dock.")
    raise OSError(f"app-menu shortcuts are not supported on {system} yet; open the window "
                  f"with dofit-gui")


def remove():
    system = platform.system()
    removed = remove_windows() if system == "Windows" else remove_linux() if system == "Linux" else []
    return ("Removed: " + ", ".join(removed)) if removed else "There was no Dofit shortcut."
