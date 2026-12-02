"""Detect the memory resources of the current machine (Linux/macOS/Windows best effort)."""
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field

GiB = 1024 ** 3


@dataclass
class GPU:
    name: str
    vram_total: int
    vram_free: int
    backend: str  # cuda / metal / rocm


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
        name, total, free = [x.strip() for x in line.split(",")]
        gpus.append(GPU(name, int(total) * 1024 ** 2, int(free) * 1024 ** 2, "cuda"))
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
    else:
        try:
            import psutil  # optional
            vm = psutil.virtual_memory()
            hw = Hardware(vm.total, vm.available, psutil.swap_memory().free, threads)
        except ImportError:
            hw = Hardware(8 * GiB, 4 * GiB, 0, threads)
    hw.gpus = _nvidia_gpus()
    return hw


def manual(ram_gb, vram_gb=0.0, threads=8):
    """Describe a hypothetical machine (to plan for someone else's computer)."""
    hw = Hardware(int(ram_gb * GiB), int(ram_gb * 0.85 * GiB), 0, threads)
    if vram_gb:
        hw.gpus.append(GPU("manual GPU", int(vram_gb * GiB), int(vram_gb * GiB), "cuda"))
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
    except OSError:
        pass
    return platform.processor() or platform.machine()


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
        for p in glob.glob("/sys/class/power_supply/*/online"):
            if "/A" in p:  # AC adapter (ADP*, AC*)
                with open(p) as f:
                    state["on_ac_power"] = f.read().strip() == "1"
        with open("/sys/firmware/acpi/platform_profile") as f:
            state["power_profile"] = f.read().strip()
    except OSError:
        pass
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
    CPU is not hybrid or this is not Linux. On a hybrid CPU, llama.cpp threads on the
    slow cores can hold the fast ones back (measured on an i9-13900H, 6P+8E, CPU only:
    6 threads 51 tok/s, 14 threads 17 tok/s), so `modelfit probe` tries both counts."""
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
        else:
            import psutil  # optional
            return psutil.cpu_count(logical=False) or os.cpu_count() or 1
    except (OSError, ValueError, ImportError):
        pass
    return max(1, (os.cpu_count() or 2) // 2)
