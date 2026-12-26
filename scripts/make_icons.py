#!/usr/bin/env python3
"""Builds the multi-resolution Windows (.ico) and macOS (.icns) icons from the
rendered PNG sizes in assets/icons/. Uses only the Python standard library.

The master artwork is assets/icon.svg; the PNG renders are checked in so that
packaging scripts on every platform only need the finished icon files.
"""

from __future__ import annotations

import struct
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ICONS = ROOT / "assets" / "icons"
ICO_SIZES = (16, 24, 32, 48, 64, 128, 256)
ICNS_CHUNKS = (
    ("icp4", 16),
    ("icp5", 32),
    ("icp6", 64),
    ("ic07", 128),
    ("ic08", 256),
    ("ic09", 512),
    ("ic10", 1024),
    ("ic11", 32),  # 16@2x
    ("ic12", 64),  # 32@2x
    ("ic13", 256),  # 128@2x
    ("ic14", 512),  # 256@2x
)


def read_png_rgba(path: Path) -> tuple[int, int, list[bytearray]]:
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path}: not a PNG")
    pos = 8
    idat = bytearray()
    width = height = bit_depth = color_type = None
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        kind = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", payload[:10])
        elif kind == b"IDAT":
            idat += payload
    if bit_depth != 8 or color_type != 6:
        raise ValueError(
            f"{path}: expected 8-bit RGBA PNG, got depth {bit_depth} type {color_type}"
        )
    raw = zlib.decompress(bytes(idat))
    stride = width * 4
    rows: list[bytearray] = []
    prev = bytearray(stride)
    pos = 0
    for _ in range(height):
        filter_type = raw[pos]
        pos += 1
        line = bytearray(raw[pos : pos + stride])
        pos += stride
        if filter_type == 1:
            for x in range(4, stride):
                line[x] = (line[x] + line[x - 4]) & 0xFF
        elif filter_type == 2:
            for x in range(stride):
                line[x] = (line[x] + prev[x]) & 0xFF
        elif filter_type == 3:
            for x in range(stride):
                left = line[x - 4] if x >= 4 else 0
                line[x] = (line[x] + ((left + prev[x]) >> 1)) & 0xFF
        elif filter_type == 4:
            for x in range(stride):
                a = line[x - 4] if x >= 4 else 0
                b = prev[x]
                c = prev[x - 4] if x >= 4 else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[x] = (line[x] + pred) & 0xFF
        elif filter_type != 0:
            raise ValueError(f"{path}: unsupported PNG filter {filter_type}")
        rows.append(line)
        prev = line
    return width, height, rows


def png_bytes(width: int, height: int, rows: list[bytearray]) -> bytes:
    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    raw = b"".join(b"\x00" + bytes(row) for row in rows)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def resize_box(rows: list[bytearray], src: int, dst: int) -> list[bytearray]:
    """Integer box-filter downsample (src must be a multiple of dst).

    Pixels are averaged in premultiplied alpha so transparent corners do not
    bleed dark fringes into the rounded edges.
    """
    if src % dst != 0:
        raise ValueError(f"cannot box-filter {src} -> {dst}")
    factor = src // dst
    out: list[bytearray] = []
    for y in range(dst):
        line = bytearray(dst * 4)
        for x in range(dst):
            r = g = b = a = 0
            for sy in range(factor):
                row = rows[y * factor + sy]
                for sx in range(factor):
                    off = (x * factor + sx) * 4
                    alpha = row[off + 3]
                    r += row[off] * alpha
                    g += row[off + 1] * alpha
                    b += row[off + 2] * alpha
                    a += alpha
            out_off = x * 4
            if a:
                line[out_off] = round(r / a)
                line[out_off + 1] = round(g / a)
                line[out_off + 2] = round(b / a)
                line[out_off + 3] = round(a / (factor * factor))
        out.append(line)
    return out


def render_png(size: int) -> bytes:
    path = ICONS / f"loki-{size}.png"
    width, height, rows = read_png_rgba(path)
    if width != size or height != size:
        raise ValueError(f"{path}: expected {size}x{size}, got {width}x{height}")
    return path.read_bytes()


def dib_entry(width: int, height: int, rows: list[bytearray]) -> bytes:
    # BITMAPINFOHEADER + bottom-up BGRA pixels + 1-bit AND mask.
    mask_stride = ((width + 31) // 32) * 4
    header = struct.pack(
        "<IiiHHIIiiII", 40, width, height * 2, 1, 32, 0, width * height * 4, 0, 0, 0, 0
    )
    pixels = bytearray()
    mask = bytearray()
    for y in range(height - 1, -1, -1):
        row = rows[y]
        for x in range(width):
            r, g, b, a = row[x * 4 : x * 4 + 4]
            pixels += bytes((b, g, r, a))
        bits = bytearray(mask_stride)
        for x in range(width):
            if row[x * 4 + 3] == 0:
                bits[x >> 3] |= 0x80 >> (x & 7)
        mask += bits
    return header + bytes(pixels) + bytes(mask)


def build_ico(out: Path) -> None:
    entries = []
    for size in ICO_SIZES:
        width, height, rows = read_png_rgba(ICONS / f"loki-{size}.png")
        if width != size or height != size:
            raise ValueError(f"loki-{size}.png has wrong size")
        entries.append((size, dib_entry(width, height, rows)))
    offset = 6 + 16 * len(entries)
    directory = bytearray(struct.pack("<HHH", 0, 1, len(entries)))
    payload = bytearray()
    for size, image in entries:
        directory += struct.pack(
            "<BBBBHHII",
            size if size < 256 else 0,
            size if size < 256 else 0,
            0,
            0,
            1,
            32,
            len(image),
            offset + len(payload),
        )
        payload += image
    out.write_bytes(bytes(directory + payload))


def build_icns(out: Path) -> None:
    chunks = bytearray()
    for kind, size in ICNS_CHUNKS:
        image = render_png(size)
        chunks += kind.encode("ascii") + struct.pack(">I", len(image) + 8) + image
    out.write_bytes(b"icns" + struct.pack(">I", len(chunks) + 8) + bytes(chunks))


def main() -> int:
    # 128 is normalized from the 512 render with an exact 4x box filter (the
    # headless rasterizer occasionally emitted an empty frame at exactly 128).
    src_w, src_h, src_rows = read_png_rgba(ICONS / "loki-512.png")
    if src_w != 512 or src_h != 512:
        raise ValueError("loki-512.png must be 512x512")
    reduced = resize_box(src_rows, 512, 128)
    (ICONS / "loki-128.png").write_bytes(png_bytes(128, 128, reduced))

    build_ico(ROOT / "assets" / "loki.ico")
    build_icns(ROOT / "assets" / "loki.icns")
    print(
        f"wrote {ROOT / 'assets' / 'loki.ico'} ({(ROOT / 'assets' / 'loki.ico').stat().st_size} bytes)"
    )
    print(
        f"wrote {ROOT / 'assets' / 'loki.icns'} ({(ROOT / 'assets' / 'loki.icns').stat().st_size} bytes)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
