import json
import os
import struct

from modelfit import hardware, planner

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
GiB, MiB = 1024 ** 3, 1024 ** 2

# The machine the measurements were taken on (RTX 4050 Laptop, 15 GB RAM).
TEST_RAM_TOTAL = 15331440 * 1024
TEST_VRAM_TOTAL = 6141 * MiB


def load_profile(name):
    with open(os.path.join(DATA, f"profile-{name}.json")) as f:
        return planner.ModelProfile(**json.load(f))


def load_measured():
    with open(os.path.join(DATA, "measured.json")) as f:
        return json.load(f)


def test_machine(ram_available=6.3e9, vram_free=6042943488):
    hw = hardware.Hardware(TEST_RAM_TOTAL, int(ram_available), 0, 16)
    hw.gpus.append(hardware.GPU("RTX 4050 Laptop", TEST_VRAM_TOTAL, int(vram_free), "cuda"))
    return hw


class Calibration:
    """Context manager: temporarily replace planner.CAL."""

    def __init__(self, values=None):
        self.values = values or {}

    def __enter__(self):
        self.saved = dict(planner.CAL)
        planner.CAL.update(self.values)

    def __exit__(self, *exc):
        planner.CAL.clear()
        planner.CAL.update(self.saved)


def _s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, metadata, tensors, data_bytes, align=32):
    """Write a minimal GGUF v3 file. metadata: {key: (type_id, value)};
    tensors: [(name, shape, ggml_type, offset)]."""
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata)))
    for k, (vt, v) in metadata.items():
        out += _s(k) + struct.pack("<I", vt)
        if vt == 8:
            out += _s(v)
        elif vt == 9:
            itype, items = v
            out += struct.pack("<IQ", itype, len(items))
            for it in items:
                out += struct.pack("<I", it)
        else:
            out += struct.pack({4: "<I", 5: "<i", 6: "<f", 10: "<Q"}[vt], v)
    for name, shape, gtype, off in tensors:
        out += _s(name) + struct.pack("<I", len(shape))
        out += b"".join(struct.pack("<Q", d) for d in shape)
        out += struct.pack("<IQ", gtype, off)
    out += b"\0" * (-len(out) % align)
    out += b"\0" * data_bytes
    with open(path, "wb") as f:
        f.write(out)
