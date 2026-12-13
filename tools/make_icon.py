"""Draw the Dofit icon (the same shapes as shortcut.ICON_SVG) as PNGs and write dofit/icon.py.

  python3 tools/make_icon.py

Pure Python, so no SVG renderer is needed: each pixel is the average of 6x6 samples tested
against the shapes. Tk 8.6 cannot read SVG, but it reads PNG, so the window uses these.
"""
import base64
import math
import os
import struct
import zlib

SIZES = (16, 24, 32, 48, 64, 128, 256)
SAMPLES = 6
TOP, BOTTOM = (0x3b, 0x82, 0xf6), (0x7c, 0x3a, 0xed)      # gradient, top-left to bottom-right
OUT = os.path.join(os.path.dirname(__file__), "..", "dofit", "icon.py")


def round_box(x, y, x0, y0, x1, y1, r):
    """Signed distance to a rounded rectangle (negative inside)."""
    cx, cy, bx, by = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 - r, (y1 - y0) / 2 - r
    qx, qy = abs(x - cx) - bx, abs(y - cy) - by
    return math.hypot(max(qx, 0), max(qy, 0)) + min(max(qx, qy), 0) - r


def seg_dist(x, y, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(x - ax - t * dx, y - ay - t * dy)


PINS = ([(c, 22, c, 34) for c in (50, 64, 78)] + [(c, 94, c, 106) for c in (50, 64, 78)]
        + [(22, c, 34, c) for c in (50, 64, 78)] + [(94, c, 106, c) for c in (50, 64, 78)])


def sample(x, y):
    """(r, g, b, a) at a point of the 128x128 drawing."""
    if round_box(x, y, 8, 8, 120, 120, 26) > 0:
        return 0.0, 0.0, 0.0, 0.0
    t = min(1.0, max(0.0, ((x - 8) + (y - 8)) / 224))
    color = [TOP[i] + (BOTTOM[i] - TOP[i]) * t for i in range(3)]
    white = (abs(round_box(x, y, 34, 34, 94, 94, 10)) <= 3                 # chip outline
             or any(seg_dist(x, y, *p) <= 3 for p in PINS)                 # pins
             or (52 <= x <= 62 and 50 <= y <= 78)                          # the D
             or (x >= 62 and math.hypot(x - 62, y - 64) <= 14))
    if white:
        color = [255.0] * 3
    return color[0], color[1], color[2], 1.0


def render(size):
    rows = []
    scale = 128 / size
    for py in range(size):
        row = bytearray([0])                                  # PNG filter: none
        for px in range(size):
            acc = [0.0] * 4
            for sy in range(SAMPLES):
                for sx in range(SAMPLES):
                    r, g, b, a = sample((px + (sx + 0.5) / SAMPLES) * scale,
                                        (py + (sy + 0.5) / SAMPLES) * scale)
                    acc[0] += r * a
                    acc[1] += g * a
                    acc[2] += b * a
                    acc[3] += a
            n = SAMPLES * SAMPLES
            alpha = acc[3] / n
            rgb = [round(c / acc[3]) if acc[3] else 0 for c in acc[:3]]
            row += bytes(rgb + [round(alpha * 255)])
        rows.append(bytes(row))
    return png(size, b"".join(rows))


def png(size, raw):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def main():
    lines = ['"""The Dofit icon as PNGs, for the window. Made by tools/make_icon.py: do not edit."""',
             "", "PNG = {"]
    for s in SIZES:
        data = base64.b64encode(render(s)).decode()
        lines.append(f"    {s}: (")
        lines += [f'        "{data[i:i + 88]}"' for i in range(0, len(data), 88)]
        lines.append("    ),")
    lines += ["}", ""]
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"wrote {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
