#!/usr/bin/env python3
"""Ask the device for sprites over serial and save what it drew as a PNG.

    python3 tools/serial_sprites.py /dev/cu.usbmodem1101 out.png knight slime   (needs pyserial)
"""
import json
import struct
import sys
import time
import zlib
from pathlib import Path

import serial

BG = (40, 40, 48)


def write_png(path, rows):
    h, w = len(rows), len(rows[0])
    raw = b"".join(b"\x00" + bytes(c for px in r for c in px) for r in rows)
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    open(path, "wb").write(png + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def main():
    port, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    layout = json.load(open(Path(__file__).resolve().parent.parent / "firmware" / "model" / "tokenizer.json"))
    pal = [tuple(c) for c in layout["palette"]]
    s = serial.Serial(port, 115200, timeout=0.2)
    time.sleep(2)
    s.read(100000)
    sprites = []
    for name in names:
        s.write((name + "\n").encode())
        buf, t0 = "", time.time()
        while "--- done" not in buf and time.time() - t0 < 120:
            buf += s.read(4096).decode(errors="replace")
        lines = buf.split(">>> ", 1)[1].splitlines()
        grid = [[int(v) for v in l.split()] for l in lines[1:17]]
        print(lines[0], [l for l in lines if l.startswith("---")][0])
        sprites.append(grid)
    scale, rows = 8, []
    for y in range(16 * scale):
        row = []
        for g in sprites:
            row += [BG if g[y // scale][x // scale] == 0 else pal[g[y // scale][x // scale]]
                    for x in range(16 * scale)] + [(255, 255, 255)] * 2
        rows.append(row)
    write_png(out, rows)
    print("saved", out)


if __name__ == "__main__":
    main()
