"""Detect the memory resources of the current machine (Linux/macOS/Windows, and Android
phones through Termux; best effort)."""
import ctypes
import glob
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass, field

GiB = 1024 ** 3


@dataclass
class GPU:
    name: str
    vram_total: int
    vram_free: int
    backend: str  # cuda / metal / amd


@dataclass
class Phone:
    """What `dofit hw` shows about an Android phone. The GPU is not planned for: it shares
    the phone's memory with the CPU and, for generating text, is about as fast as the CPU."""
    device: str = ""            # "Samsung SM-S928B"
    soc: str = ""               # "Snapdragon 8 Gen 3 (SM8650)"
    gpu: str = ""               # "Adreno 750"
    android: str = ""           # Android version, "14"
    big_cores: int = 0          # cores llama.cpp should use (not the small power-saving ones)
    little_cores: int = 0
    backends: list = field(default_factory=list)   # llama.cpp GPU support found: vulkan, opencl
    ram_free_now: int = 0       # MemAvailable right now, before Android closes background apps


@dataclass
class Hardware:
    ram_total: int
    ram_available: int
    swap_free: int
    cpu_threads: int
    gpus: list = field(default_factory=list)
    ram_reserve: int = None     # RAM to leave free; None: the planner's default
    phone: Phone = None         # set on Android

    @property
    def vram_free(self):
        return sum(g.vram_free for g in self.gpus)


def _linux_meminfo():
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            info[k] = int(v.split()[0]) * 1024
    return info


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64)]


def _windows_memory():
    """(RAM total, RAM available, swap free) from GlobalMemoryStatusEx."""
    m = _MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        raise OSError("GlobalMemoryStatusEx failed")
    # the "page file" figures count RAM + page file together
    return m.ullTotalPhys, m.ullAvailPhys, max(0, m.ullAvailPageFile - m.ullAvailPhys)


def parse_core_records(raw):
    """Efficiency class of each physical core, from the buffer that
    GetLogicalProcessorInformationEx(RelationProcessorCore) fills: records of
    (Relationship u32, Size u32, Flags u8, EfficiencyClass u8, ...). A higher class
    is a faster core (Intel P-cores); all equal on a CPU that is not hybrid."""
    classes, off = [], 0
    while off + 10 <= len(raw):
        relationship, size = struct.unpack_from("<II", raw, off)
        if size == 0:
            break
        if relationship == 0:               # RelationProcessorCore
            classes.append(raw[off + 9])
        off += size
    return classes


def _windows_cores():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    n = ctypes.c_uint32(0)
    k.GetLogicalProcessorInformationEx(0, None, ctypes.byref(n))
    buf = ctypes.create_string_buffer(n.value)
    if not k.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(n)):
        raise OSError("GetLogicalProcessorInformationEx failed")
    return parse_core_records(buf.raw[:n.value])


def _nvidia_gpus():
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        # Some GPUs report no memory of their own ("[N/A]", e.g. ones sharing system RAM):
        # skip them rather than stop with a traceback; --vram plans for them.
        try:
            name, total, free = (x.strip() for x in line.rsplit(",", 2))
            total, free = int(total), int(free)
        except ValueError:
            continue
        gpus.append(GPU(name, total * 1024 ** 2, free * 1024 ** 2, "cuda"))
    return gpus


AMD_MIN_VRAM = 2 * GiB   # below this an AMD chip is a processor's built-in graphics


def _read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return ""


def _amd_gpus(drm="/sys/class/drm"):
    """AMD graphics cards on Linux, read from the amdgpu driver (no tools needed). llama.cpp
    uses them through its Vulkan or ROCm builds. Built-in graphics with only a small slice of
    RAM set aside are left out: a model placed there gains nothing."""
    try:
        cards = sorted((d for d in os.listdir(drm) if re.fullmatch(r"card\d+", d)),
                       key=lambda d: int(d[4:]))
    except OSError:
        return []
    gpus = []
    for card in cards:
        dev = os.path.join(drm, card, "device")
        if _read(os.path.join(dev, "vendor")).lower() != "0x1002":
            continue
        try:
            total = int(_read(os.path.join(dev, "mem_info_vram_total")))
            used = int(_read(os.path.join(dev, "mem_info_vram_used")) or 0)
        except ValueError:
            continue
        if total < AMD_MIN_VRAM:
            continue
        name = _read(os.path.join(dev, "product_name")) or "AMD Radeon GPU"
        gpus.append(GPU(name, total, max(0, total - used), "amd"))
    return gpus


# ---- Android (Termux) -----------------------------------------------------------------------

def is_android(env=None, root="/"):
    """True inside Termux (or another Android shell). Python reports 'Linux' there (or, since
    3.13 built for Android, 'android')."""
    env = os.environ if env is None else env
    return bool(env.get("TERMUX_VERSION") or "com.termux" in env.get("PREFIX", "")
                or sys.platform == "android"
                or os.path.exists(os.path.join(root, "system", "build.prop")))


def _getprop(key):
    """An Android system property ('' when unknown or not on Android)."""
    exe = shutil.which("getprop") or ("/system/bin/getprop"
                                      if os.path.exists("/system/bin/getprop") else None)
    if not exe:
        return ""
    try:
        return subprocess.run([exe, key], capture_output=True, text=True,
                              timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


# Qualcomm part numbers (ro.soc.model) of common phone chips, for a readable name.
SNAPDRAGON = {"SM8450": "Snapdragon 8 Gen 1", "SM8475": "Snapdragon 8+ Gen 1",
              "SM8550": "Snapdragon 8 Gen 2", "SM8650": "Snapdragon 8 Gen 3",
              "SM8750": "Snapdragon 8 Elite"}
# ARM's small power-saving cores (CPU part in /proc/cpuinfo, implementer 0x41). llama.cpp
# threads on them hold the big cores back: every thread waits for the slowest one.
LITTLE_PARTS = {0xd03, 0xd04, 0xd05, 0xd46, 0xd80}   # Cortex-A53, A35, A55, A510, A520
LITTLE_FREQ = 0.7     # without CPU parts: cores below 70% of the fastest clock count as small


def soc_name(getprop=None, cpuinfo=""):
    getprop = getprop or _getprop
    model = getprop("ro.soc.model")
    maker = getprop("ro.soc.manufacturer")
    if model:
        known = SNAPDRAGON.get(model.upper())
        if known:
            return f"{known} ({model})"
        return f"{maker} {model}".strip() if maker and maker.upper() not in ("QTI", "QCOM") \
            else model
    for line in cpuinfo.splitlines():
        if line.lower().startswith("hardware"):
            return line.split(":", 1)[1].strip()
    return getprop("ro.board.platform") or getprop("ro.hardware")


def gpu_name(getprop=None, root="/"):
    getprop = getprop or _getprop
    adreno = _read(os.path.join(root, "sys/class/kgsl/kgsl-3d0/gpu_model"))   # "Adreno750v2"
    m = re.match(r"adreno\s*(\d+)", adreno, re.I)
    if m:
        return f"Adreno {m.group(1)}"
    for path in glob.glob(os.path.join(root, "sys/devices/platform/*mali*/gpuinfo")):
        info = _read(path)                                     # "Mali-G715 10 cores r0p0 ..."
        if info:
            return " ".join(info.split()[:3]) if "cores" in info.split()[:3] else info.split()[0]
    egl = getprop("ro.hardware.egl")                           # "adreno", "mali", ...
    return egl.capitalize() if egl else ""


def parse_cpuinfo_parts(text):
    """{cpu number: (implementer, part)} from /proc/cpuinfo on ARM."""
    parts, cpu, impl = {}, None, None
    for line in text.splitlines():
        key, _, val = line.partition(":")
        key, val = key.strip().lower(), val.strip()
        try:
            if key == "processor":
                cpu, impl = int(val), None
            elif key == "cpu implementer":
                impl = int(val, 16)
            elif key == "cpu part" and cpu is not None:
                parts[cpu] = (impl, int(val, 16))
        except ValueError:
            continue
    return parts


def cpu_clusters(root="/", cpuinfo=""):
    """[(max clock kHz, little?, [cpu numbers])], fastest first, for a phone's CPU groups.
    Little cores come from the CPU part (ARM's small cores) or, without it, the clock."""
    freqs = {}
    for d in glob.glob(os.path.join(root, "sys/devices/system/cpu/cpu[0-9]*")):
        try:
            n = int(os.path.basename(d)[3:])
        except ValueError:
            continue
        f = _read(os.path.join(d, "cpufreq", "cpuinfo_max_freq"))
        freqs[n] = int(f) if f.isdigit() else 0
    if not freqs:
        return []
    parts = parse_cpuinfo_parts(cpuinfo)
    top = max(freqs.values())
    groups = {}
    for n, f in freqs.items():
        impl, part = parts.get(n, (None, None))
        if part is not None:
            little = impl == 0x41 and part in LITTLE_PARTS
        else:
            little = bool(top) and f < LITTLE_FREQ * top
        groups.setdefault((f, little), []).append(n)
    return sorted(((f, little, sorted(c)) for (f, little), c in groups.items()),
                  key=lambda g: (g[1], -g[0]))


def big_little(clusters):
    """(big cores, little cores). All cores count as big when none is little."""
    little = sum(len(c) for _, is_little, c in clusters if is_little)
    total = sum(len(c) for _, _, c in clusters)
    return (total - little, little) if total > little else (total, 0)


def thread_options(clusters):
    """Thread counts worth trying on a phone, best guess first: all big cores, then only the
    fastest groups (measured on one phone: 8 of 10 cores 30 tok/s, all 10 only 22)."""
    big, _ = big_little(clusters)
    out, n = [big] if big else [], 0
    for _, little, cpus in clusters:
        if little:
            break
        n += len(cpus)
        if 2 <= n < big and n not in out:
            out.append(n)
    return out[:3]


def llama_backends(prefix=None, server=None):
    """llama.cpp GPU support installed next to llama-server (Termux: pkg install
    llama-cpp-backend-vulkan or llama-cpp-backend-opencl)."""
    prefix = prefix if prefix is not None else os.environ.get("PREFIX", "")
    dirs = [os.path.join(prefix, "lib"), os.path.join(prefix, "bin")] if prefix else []
    if server:
        dirs.append(os.path.dirname(os.path.realpath(server)))
    found = []
    for name in ("vulkan", "opencl"):
        if any(os.path.exists(os.path.join(d, f"libggml-{name}.so")) for d in dirs):
            found.append(name)
    return found


# Android closes background apps when a foreground app needs memory, so what a phone can
# give a model is more than MemAvailable shows. System and launcher keep about 45%.
ANDROID_USABLE = 0.55
ANDROID_RESERVE_SHARE = 0.12     # and leave this much (at least 1.5 GiB) so Termux is not closed


def android_reserve(ram_total):
    return max(int(1.5 * GiB), int(ram_total * ANDROID_RESERVE_SHARE))


def detect_android(mi, root="/", getprop=None, cpuinfo=None):
    """Hardware of an Android phone from /proc/meminfo (mi) and the system properties."""
    getprop = getprop or _getprop
    if cpuinfo is None:
        cpuinfo = _read(os.path.join(root, "proc/cpuinfo"))
    clusters = cpu_clusters(root, cpuinfo)
    big, little = big_little(clusters)
    if not big:
        big = os.cpu_count() or 4
    total = mi["MemTotal"]
    now = mi.get("MemAvailable", mi.get("MemFree", 0))
    maker = getprop("ro.product.manufacturer").capitalize()
    model = getprop("ro.product.model")
    device = model if model.lower().startswith(maker.lower()) else f"{maker} {model}".strip()
    phone = Phone(device=device or "Android phone",
                  soc=soc_name(getprop, cpuinfo), gpu=gpu_name(getprop, root),
                  android=getprop("ro.build.version.release"),
                  big_cores=big, little_cores=little,
                  backends=llama_backends(server=shutil.which("llama-server")),
                  ram_free_now=now)
    hw = Hardware(total, max(now, int(total * ANDROID_USABLE)), mi.get("SwapFree", 0), big,
                  ram_reserve=android_reserve(total), phone=phone)
    hw.clusters = clusters
    return hw


def detect():
    system = platform.system()
    threads = physical_cores()
    if is_android():
        # no NVIDIA/AMD cards to look for; the phone's GPU shares its memory (see Phone)
        return detect_android(_linux_meminfo())
    if system == "Linux":
        mi = _linux_meminfo()
        hw = Hardware(mi["MemTotal"], mi.get("MemAvailable", mi["MemFree"]),
                      mi.get("SwapFree", 0), threads)
    elif system == "Darwin":
        total = int(subprocess.run(["sysctl", "-n", "hw.memsize"],
                                   capture_output=True, text=True).stdout)
        # Apple Silicon: unified memory; Metal can use ~2/3-3/4 of it by default.
        hw = Hardware(total, int(total * 0.6), 0, threads)
        if platform.machine() == "arm64":
            hw.gpus.append(GPU("Apple Silicon (unified)", int(total * 0.67),
                               int(total * 0.6), "metal"))
        return hw
    elif system == "Windows":
        hw = Hardware(*_windows_memory(), threads)
    else:
        try:
            import psutil  # optional
            vm = psutil.virtual_memory()
            hw = Hardware(vm.total, vm.available, psutil.swap_memory().free, threads)
        except ImportError:
            hw = Hardware(8 * GiB, 4 * GiB, 0, threads)
    hw.gpus = _nvidia_gpus()
    if not hw.gpus and system == "Linux":
        # Only without an NVIDIA card: a CUDA build of llama.cpp would not use the AMD one.
        hw.gpus = _amd_gpus()
    return hw


def manual(ram_gb, vram_gb=0.0, threads=8, phone=False):
    """Describe a hypothetical machine (to plan for someone else's computer, or with
    phone=True an Android phone with this much RAM)."""
    if phone:
        total = int(ram_gb * GiB)
        usable = int(total * ANDROID_USABLE)
        hw = Hardware(total, usable, 0, min(threads, 6), ram_reserve=android_reserve(total),
                      phone=Phone(device=f"Android phone with {ram_gb:g} GB",
                                  big_cores=min(threads, 6), ram_free_now=usable))
        hw.manual = True
        return hw
    hw = Hardware(int(ram_gb * GiB), int(ram_gb * 0.85 * GiB), 0, threads)
    if vram_gb:
        hw.gpus.append(GPU("manual GPU", int(vram_gb * GiB), int(vram_gb * GiB), "cuda"))
    hw.manual = True          # not this machine: no warnings about its power state
    return hw


def cpu_name():
    if is_android():                     # ARM /proc/cpuinfo has no "model name"
        return soc_name(cpuinfo=_read("/proc/cpuinfo")) or platform.machine()
    system = platform.system()
    try:
        if system == "Linux":
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        elif system == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True).stdout.strip()
        elif system == "Windows":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _num(x):
    try:
        return float(x.strip().split()[0])
    except (ValueError, IndexError, AttributeError):
        return None


def gpu_power():
    """Power limits of the first NVIDIA GPU in watts: {"limit_w", "default_w", "max_w"} (None
    when unknown). A laptop's power-saving mode lowers the enforced limit: on the Windows test
    PC (RTX 4050) it capped the GPU at 20 W and generation ran 6x slower."""
    if not shutil.which("nvidia-smi"):
        return {}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=enforced.power.limit,"
                              "power.default_limit,power.max_limit", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    first = out.strip().splitlines()[0] if out.strip() else ""
    vals = [_num(v) for v in first.split(",")] if first else []
    if len(vals) != 3:
        return {}
    return dict(zip(("limit_w", "default_w", "max_w"), vals))


LOW_POWER_PROFILES = ("low-power", "quiet", "cool")


def speed_warnings(state):
    """Plain-language warnings for a machine_state() that slows models down."""
    out = []
    if state.get("on_ac_power") is False:
        out.append("running on battery: laptops are often 2-3x slower; plug in for full speed")
    if state.get("power_profile") in LOW_POWER_PROFILES:
        out.append(f"power profile is '{state['power_profile']}': choose 'balanced' or "
                   f"'performance' for full speed")
    lim, dft = state.get("gpu_power_w"), state.get("gpu_default_power_w")
    if lim and dft and lim < 0.75 * dft:
        out.append(f"the GPU is held to {lim:.0f} W of its usual {dft:.0f} W (power-saving "
                   f"mode?): models run much slower; switch the laptop to its "
                   f"performance or balanced mode")
    return out


def state_differs(then, now):
    """Why speeds measured in state `then` (a calibration) may not hold in state `now`."""
    out = []
    if then.get("on_ac_power") is True and now.get("on_ac_power") is False:
        out.append("calibrated on mains power, now on battery")
    a, b = then.get("gpu_power_w"), now.get("gpu_power_w")
    if a and b and (b < 0.75 * a or a < 0.75 * b):
        out.append(f"calibrated with the GPU at {a:.0f} W, now {b:.0f} W")
    return out


def machine_id(hw):
    """Key for per-machine calibration: CPU + GPUs + RAM size."""
    gpus = "+".join(g.name for g in hw.gpus) or "no-gpu"
    return f"{cpu_name()} | {gpus} | {round(hw.ram_total / GiB)}GB"


def machine_state(hw=None):
    """Things that change speed between runs on the same machine (esp. laptops)."""
    hw = hw or detect()
    state = {"ram_available": hw.ram_available,
             "vram_free": hw.vram_free if hw.gpus else 0}
    try:
        # The battery says best whether the laptop runs on it; AC/ADP* "online" misses
        # USB-C chargers (ucsi-source-psy-*).
        statuses = []
        for p in glob.glob("/sys/class/power_supply/BAT*/status"):
            with open(p) as f:
                statuses.append(f.read().strip())
        online = []
        for p in glob.glob("/sys/class/power_supply/*/online"):
            with open(p) as f:
                online.append(f.read().strip() == "1")
        if statuses:
            state["on_ac_power"] = "Discharging" not in statuses
        elif online:
            state["on_ac_power"] = any(online)
        with open("/sys/firmware/acpi/platform_profile") as f:
            state["power_profile"] = f.read().strip()
    except OSError:
        pass
    if platform.system() == "Windows":
        class POWER(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_uint8), ("BatteryFlag", ctypes.c_uint8),
                        ("BatteryLifePercent", ctypes.c_uint8), ("Reserved", ctypes.c_uint8),
                        ("BatteryLifeTime", ctypes.c_uint32),
                        ("BatteryFullLifeTime", ctypes.c_uint32)]
        ps = POWER()
        try:
            if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(ps)) and \
                    ps.ACLineStatus in (0, 1):
                state["on_ac_power"] = ps.ACLineStatus == 1
        except OSError:
            pass
    pw = gpu_power()
    if pw.get("limit_w"):
        state["gpu_power_w"] = pw["limit_w"]
    if pw.get("default_w"):
        state["gpu_default_power_w"] = pw["default_w"]
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu",
                                  "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout
            state["gpu_temp_c"] = int(out.split()[0])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            pass
    return state


def _cpulist(text):
    """Parse a Linux CPU list such as '0-11,16' into a set of CPU numbers."""
    cpus = set()
    for part in text.strip().split(","):
        if part:
            lo, _, hi = part.partition("-")
            cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def performance_cores():
    """Physical performance cores on a hybrid CPU (Intel P-cores), or None when the
    CPU is not hybrid or the OS does not say (macOS: physical_cores() already counts
    only the performance cores). On a hybrid CPU, llama.cpp threads on the
    slow cores can hold the fast ones back (measured on an i9-13900H, 6P+8E, CPU only:
    6 threads 51 tok/s, 14 threads 17 tok/s), so `dofit probe` tries both counts."""
    if is_android():
        opts = thread_options(cpu_clusters(cpuinfo=_read("/proc/cpuinfo")))
        return opts[1] if len(opts) > 1 else None
    if platform.system() == "Windows":
        try:
            classes = _windows_cores()
        except (OSError, AttributeError):
            return None
        if len(set(classes)) < 2:
            return None
        return classes.count(max(classes))
    try:
        with open("/sys/devices/cpu_core/cpus") as f:
            cpus = _cpulist(f.read())
        if not os.path.exists("/sys/devices/cpu_atom/cpus"):
            return None
        cores = set()
        for c in cpus:
            d = f"/sys/devices/system/cpu/cpu{c}/topology"
            with open(f"{d}/physical_package_id") as f:
                pkg = f.read().strip()
            with open(f"{d}/core_id") as f:
                cores.add((pkg, f.read().strip()))
        return len(cores) or None
    except (OSError, ValueError):
        return None


def physical_cores():
    """Best llama.cpp thread count: one per physical core. Hyper-threads compete
    for the same memory bandwidth (measured: 16 threads 17.0 tok/s vs 22 -> 13.1
    on a 16-core/22-thread Core Ultra 7 155H)."""
    system = platform.system()
    if is_android():
        big, _ = big_little(cpu_clusters(cpuinfo=_read("/proc/cpuinfo")))
        return big or os.cpu_count() or 4
    try:
        if system == "Linux":
            cores = set()
            for d in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology"):
                with open(f"{d}/physical_package_id") as f:
                    pkg = f.read().strip()
                with open(f"{d}/core_id") as f:
                    cores.add((pkg, f.read().strip()))
            if cores:
                return len(cores)
        elif system == "Darwin":
            return int(subprocess.run(["sysctl", "-n", "hw.perflevel0.physicalcpu"],
                                      capture_output=True, text=True).stdout or
                       subprocess.run(["sysctl", "-n", "hw.physicalcpu"],
                                      capture_output=True, text=True).stdout)
        elif system == "Windows":
            cores = _windows_cores()
            if cores:
                return len(cores)
        else:
            import psutil  # optional
            return psutil.cpu_count(logical=False) or os.cpu_count() or 1
    except (OSError, ValueError, ImportError, AttributeError):
        pass
    return max(1, (os.cpu_count() or 2) // 2)
