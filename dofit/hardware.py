"""Detect the memory resources of the current machine (Linux/macOS/Windows best effort)."""
import ctypes
import os
import platform
import re
import shutil
import struct
import subprocess
from dataclasses import dataclass, field

GiB = 1024 ** 3


@dataclass
class GPU:
    name: str
    vram_total: int
    vram_free: int
    backend: str  # cuda / metal / amd


@dataclass
class Hardware:
    ram_total: int
    ram_available: int
    swap_free: int
    cpu_threads: int
    gpus: list = field(default_factory=list)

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


def detect():
    system = platform.system()
    threads = physical_cores()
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


def manual(ram_gb, vram_gb=0.0, threads=8):
    """Describe a hypothetical machine (to plan for someone else's computer)."""
    hw = Hardware(int(ram_gb * GiB), int(ram_gb * 0.85 * GiB), 0, threads)
    if vram_gb:
        hw.gpus.append(GPU("manual GPU", int(vram_gb * GiB), int(vram_gb * GiB), "cuda"))
    hw.manual = True          # not this machine: no warnings about its power state
    return hw


def cpu_name():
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
        import glob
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
    try:
        if system == "Linux":
            import glob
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
