#!/usr/bin/env python3
"""Fit small fixed palettes to the Pixel Art Atlas sprites and render a comparison.

The atlas uses 4,096 colours. For the device, every sprite is mapped to one shared
palette of K colours plus transparent, so each pixel is one of K+1 tokens.

    python3 palette.py data/atlas palette_test.png   (writes palette16/32/64.npy beside the image)
"""
import json
import re
import sys
from pathlib import Path

import struct
import zlib

import numpy as np


def write_png(path, rgb):
    """Write an (H, W, 3) uint8 array as a PNG with only the standard library."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    open(path, "wb").write(png + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))

CHARACTERS = """knight wizard witch robot slime ghost dragon skeleton zombie goblin pirate ninja
alien cat frog monster""".split()


def head_class(subject):
    """'fire dragon' -> 'dragon'; 'dragon shield' -> None."""
    last = subject.split()[-1]
    last = re.sub(r"s$", "", last)
    return last if last in CHARACTERS else None


def fit_palette(colours, weights, k, iters=30, seed=0):
    """Weighted k-means over the atlas palette (4,096 colours, weighted by pixel count)."""
    rng = np.random.default_rng(seed)
    x = colours.astype(np.float64)
    centres = x[rng.choice(len(x), k, replace=False, p=weights / weights.sum())]
    for _ in range(iters):
        d = ((x[:, None, :] - centres[None]) ** 2).sum(-1)
        a = d.argmin(1)
        for j in range(k):
            m = a == j
            if m.any():
                centres[j] = (x[m] * weights[m, None]).sum(0) / weights[m].sum()
    return np.round(centres).astype(np.uint8)


def remap(atlas_palette, small):
    """Atlas colour index -> small palette index (1..K); 0 stays transparent."""
    d = ((atlas_palette[:, None, :].astype(int) - small[None].astype(int)) ** 2).sum(-1)
    m = d.argmin(1) + 1
    m[0] = 0
    return m


def render(rows, palette, scale=6):
    """rows: (N, 256) indices into palette (0 = transparent) -> one image strip."""
    tiles = []
    for r in rows:
        px = r.reshape(16, 16)
        rgb = palette[px]
        rgb[px == 0] = (40, 40, 48)       # dark background for transparent
        tiles.append(np.kron(rgb, np.ones((scale, scale, 1), dtype=np.uint8)))
    gap = np.full((16 * scale, 2, 3), 255, np.uint8)
    return np.concatenate(sum([[t, gap] for t in tiles], []), axis=1)


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    tokens = np.load(src / "tokens.npy", mmap_mode="r", allow_pickle=False)
    pal = np.load(src / "palette.npy", allow_pickle=False)
    objects = json.load(open(src / "objects.json"))
    rng = np.random.default_rng(1)
    chars = [i for i, s in enumerate(objects) if head_class(s)]
    print(f"{len(chars):,} character sprites")
    sample = np.asarray(tokens[np.sort(rng.permutation(chars))])
    counts = np.bincount(sample.ravel(), minlength=len(pal)).astype(np.float64)
    counts[0] = 0                          # transparent is not a colour to fit
    show = np.asarray(tokens[np.sort(rng.choice(chars, 14, replace=False))])
    strips = [render(show, pal.copy())]
    for k in (64, 32, 16):
        small = fit_palette(pal, counts + 1e-9, k)
        m = remap(pal, small)
        full = np.vstack([[0, 0, 0], small]).astype(np.uint8)
        q = m[sample]
        err = np.sqrt(((pal[sample].astype(int) - full[q].astype(int)) ** 2).sum(-1))[sample != 0].mean()
        print(f"{k} colours: mean error {err:.1f} (0-441 scale)")
        strips.append(render(m[show], full))
        np.save(out.parent / f"palette{k}.npy", small)
    bar = np.full((4, strips[0].shape[1], 3), 255, np.uint8)
    write_png(out, np.concatenate(sum([[s, bar] for s in strips], []), axis=0))
    print(f"rows: original, 64, 32, 16 colours -> {out}")


if __name__ == "__main__":
    main()
