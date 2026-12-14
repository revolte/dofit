"""Minimal, dependency-free GGUF header reader.

Reads only metadata and tensor descriptors (never the weights), so it is fast
even for 100+ GB model files.
"""
import os
import re
import struct
from dataclasses import dataclass, field

GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
    26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0",
    35: "TQ2_0", 39: "MXFP4",
}

# value type id -> struct format (scalars)
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
            7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_STRING, _ARRAY = 8, 9
_MAX_KEEP_ARRAY = 4096  # don't keep huge arrays (tokenizer vocab) in memory


@dataclass
class Tensor:
    name: str
    shape: tuple
    ggml_type: int
    offset: int
    nbytes: int = 0

    @property
    def type_name(self):
        return GGML_TYPE_NAMES.get(self.ggml_type, f"type{self.ggml_type}")


@dataclass
class GGUFModel:
    path: str
    metadata: dict = field(default_factory=dict)
    tensors: list = field(default_factory=list)
    array_lengths: dict = field(default_factory=dict)
    file_size: int = 0

    @property
    def arch(self):
        return self.metadata.get("general.architecture", "unknown")

    def get(self, key, default=None):
        """Get an architecture-scoped key, e.g. get('block_count')."""
        return self.metadata.get(f"{self.arch}.{key}", default)


class _Reader:
    def __init__(self, f):
        self.f = f

    def read(self, fmt):
        size = struct.calcsize(fmt)
        data = self.f.read(size)
        if len(data) != size:
            raise ValueError("unexpected end of file while reading GGUF header")
        return struct.unpack(fmt, data)[0]

    def string(self):
        n = self.read("<Q")
        return self.f.read(n).decode("utf-8", errors="replace")

    def value(self, vtype):
        if vtype in _SCALARS:
            return self.read(_SCALARS[vtype])
        if vtype == _STRING:
            return self.string()
        if vtype == _ARRAY:
            itype = self.read("<I")
            count = self.read("<Q")
            if itype in _SCALARS and count > _MAX_KEEP_ARRAY:
                # skip fast without decoding
                self.f.seek(struct.calcsize(_SCALARS[itype]) * count, os.SEEK_CUR)
                return _SkippedArray(count)
            items = [self.value(itype) for _ in range(count)]
            return items if count <= _MAX_KEEP_ARRAY else _SkippedArray(count)
        raise ValueError(f"unknown GGUF value type {vtype}")


class _SkippedArray:
    def __init__(self, count):
        self.count = count

    def __len__(self):
        return self.count

    def __repr__(self):
        return f"<array len={self.count}>"


def shard_paths(path):
    """All files of a split model ('...-00001-of-00003.gguf'), else just [path]."""
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    n = int(m.group(2))
    return [path[:m.start()] + f"-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]


class MissingPartError(FileNotFoundError):
    """A split model ('...-00002-of-00003.gguf') with some of its files not on disk."""

    def __init__(self, path, missing):
        self.path, self.missing = path, missing
        names = ", ".join(os.path.basename(m) for m in missing)
        super().__init__(
            f"{os.path.basename(path)} is one part of a model split in "
            f"{len(shard_paths(path))} files; missing in {os.path.dirname(path) or '.'}: {names}. "
            "Put every part in the same folder (a download still running? wait until it ends).")


def missing_parts(path):
    """The files of a split model that are not on disk (empty for a single file)."""
    return [p for p in shard_paths(path) if not os.path.exists(p)]


def read_gguf(path):
    """Read a local GGUF file's header (metadata + tensor table). For a split model,
    the tensors of every part are included (the first part may hold none)."""
    model = None
    missing = missing_parts(path)
    if missing:
        raise MissingPartError(path, missing)
    for p in shard_paths(path):
        with open(p, "rb") as fh:
            m = read_gguf_stream(fh, os.path.getsize(p), p)
        if model is None:
            model = m
        else:
            model.tensors.extend(m.tensors)
    return model


def read_gguf_stream(fh, file_size, path):
    """Read a GGUF header from any file-like object (local file, HTTP range reader).
    `fh` needs read(n), seek(off, whence) and tell()."""
    model = GGUFModel(path=path, file_size=file_size)
    r = _Reader(fh)
    if fh.read(4) != b"GGUF":
        raise ValueError(f"{path} is not a GGUF file")
    version = r.read("<I")
    if version < 2:
        raise ValueError(f"GGUF v{version} is too old")
    n_tensors = r.read("<Q")
    n_kv = r.read("<Q")
    for _ in range(n_kv):
        key = r.string()
        val = r.value(r.read("<I"))
        if isinstance(val, _SkippedArray):
            model.array_lengths[key] = val.count
        else:
            model.metadata[key] = val
    for _ in range(n_tensors):
        name = r.string()
        ndim = r.read("<I")
        shape = tuple(r.read("<Q") for _ in range(ndim))
        gtype = r.read("<I")
        offset = r.read("<Q")
        model.tensors.append(Tensor(name, shape, gtype, offset))
    align = model.metadata.get("general.alignment", 32)
    data_start = (fh.tell() + align - 1) // align * align

    # Tensor sizes from offset deltas: robust to any (even future) quant type.
    by_offset = sorted(model.tensors, key=lambda t: t.offset)
    data_len = model.file_size - data_start
    for i, t in enumerate(by_offset):
        end = by_offset[i + 1].offset if i + 1 < len(by_offset) else data_len
        t.nbytes = end - t.offset
    return model
