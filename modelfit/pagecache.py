"""Page-cache tools for model files, and reads that bypass the cache (disk speed).

  modelfit pagecache FILE          # how much is resident in RAM (Linux, macOS)
  modelfit pagecache FILE --evict  # drop it (simulate a cold start; Linux)

Reading past the OS cache, for `modelfit probe`'s disk test:
  Linux    evict the file's pages (posix_fadvise, no root needed), then read
  macOS    F_NOCACHE on the file descriptor
  Windows  FILE_FLAG_NO_BUFFERING (sector-aligned reads into page-aligned memory)
"""
import ctypes
import mmap
import os
import sys

WINDOWS = os.name == "nt"
_libc = None
_MAP_FAILED = ctypes.c_void_p(-1).value


def _load_libc():
    global _libc
    if _libc is None:
        if WINDOWS:
            raise OSError("page-cache residency is not available on Windows")
        lib = ctypes.CDLL(None, use_errno=True)
        lib.mmap.restype = ctypes.c_void_p
        lib.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                             ctypes.c_int, ctypes.c_long]
        lib.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
        _libc = lib
    return _libc


def resident_bytes(path):
    """Return (bytes resident in page cache, file size)."""
    libc = _load_libc()
    size = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if addr == _MAP_FAILED:
            raise OSError(ctypes.get_errno(), "mmap failed")
        try:
            n_pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
            vec = ctypes.create_string_buffer(n_pages)
            if libc.mincore(addr, size, vec) != 0:
                raise OSError(ctypes.get_errno(), "mincore failed")
            resident = sum(b & 1 for b in vec.raw)
        finally:
            libc.munmap(addr, size)
    finally:
        os.close(fd)
    return resident * mmap.PAGESIZE, size


def can_evict():
    return hasattr(os, "posix_fadvise")


def evict(path):
    """Drop the file's clean, unmapped pages from the page cache. Returns False where
    the OS offers no way to do it without admin rights (macOS, Windows)."""
    if not can_evict():
        return False
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return True


ALIGN = 4096        # offsets and sizes of uncached reads: a multiple of the sector size


class UncachedFile:
    """Positioned reads that come from the disk, not from RAM. One per thread:
    on Windows, reads through one handle are serialised."""

    def __init__(self, path):
        self.path = path
        if WINDOWS:
            self._win_open(path)
            return
        if sys.platform != "darwin":
            evict(path)
        self.fd = os.open(path, os.O_RDONLY)
        if sys.platform == "darwin":
            import fcntl
            fcntl.fcntl(self.fd, getattr(fcntl, "F_NOCACHE", 48), 1)

    def read_at(self, n, offset):
        """Read n bytes at offset (both multiples of ALIGN); returns bytes read."""
        if WINDOWS:
            return self._win_read(n, offset)
        return len(os.pread(self.fd, n, offset))

    def close(self):
        if WINDOWS:
            self._win_close()
        else:
            os.close(self.fd)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # --- Windows -------------------------------------------------------------
    def _win_open(self, path):
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateFileW.restype = wintypes.HANDLE
        k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                  ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                                  wintypes.HANDLE]
        k.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                               ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
        k.VirtualAlloc.restype = ctypes.c_void_p
        k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD,
                                   wintypes.DWORD]
        k.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        GENERIC_READ, SHARE_ALL, OPEN_EXISTING = 0x80000000, 0x7, 3
        FILE_FLAG_NO_BUFFERING = 0x20000000
        h = k.CreateFileW(os.path.abspath(path), GENERIC_READ, SHARE_ALL, None,
                          OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, None)
        if h is None or h == _MAP_FAILED:
            raise ctypes.WinError(ctypes.get_last_error())
        self._k, self._h, self._buf, self._buf_size = k, h, None, 0

    def _win_read(self, n, offset):
        from ctypes import wintypes

        class OVERLAPPED(ctypes.Structure):
            _fields_ = [("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t),
                        ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD),
                        ("hEvent", wintypes.HANDLE)]
        k = self._k
        if n > self._buf_size:          # page-aligned memory, as unbuffered reads need
            if self._buf:
                k.VirtualFree(self._buf, 0, 0x8000)
            self._buf = k.VirtualAlloc(None, n, 0x3000, 0x04)
            if not self._buf:
                raise ctypes.WinError(ctypes.get_last_error())
            self._buf_size = n
        ov = OVERLAPPED(0, 0, offset & 0xFFFFFFFF, offset >> 32, None)
        got = wintypes.DWORD(0)
        if not k.ReadFile(self._h, self._buf, n, ctypes.byref(got), ctypes.byref(ov)):
            err = ctypes.get_last_error()
            if err == 38:               # ERROR_HANDLE_EOF
                return 0
            raise ctypes.WinError(err)
        return got.value

    def _win_close(self):
        if self._buf:
            self._k.VirtualFree(self._buf, 0, 0x8000)
            self._buf = None
        self._k.CloseHandle(self._h)


if __name__ == "__main__":
    if "--evict" in sys.argv and not evict(sys.argv[1]):
        print("evicting is not supported on this system", file=sys.stderr)
    r, s = resident_bytes(sys.argv[1])
    print(f"{r / 2**30:.2f} / {s / 2**30:.2f} GiB resident ({r / s:.0%})")
