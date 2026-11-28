#!/usr/bin/env python3
"""Build sprite training files from the whole Pixel Art Atlas (1.4M sprites).

Same token layout as build_sprites.py, plus one extra start token, "other", for the
1.37M sprites that are not one of the 16 characters (potions, chests, trees, food).
Those teach the model outlines, shading and solid shapes in general; the character
sprites, repeated and mirrored, teach it what each character looks like.

    python3 build_sprites_all.py data/atlas palette32.npy $ESP32AI/data/sprites-all   (see prepare_data.sh)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from palette import CHARACTERS, head_class, remap  # noqa: E402

CHAR_REPEAT = 4      # each character sprite appears 4 times, and 4 times mirrored
CHUNK = 100_000


def main():
    src, pal_path, out_root = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    small = np.load(pal_path, allow_pickle=False)
    k = len(small)
    char_id = {c: k + 1 + i for i, c in enumerate(CHARACTERS)}
    eot = k + 1 + len(CHARACTERS)
    other = eot + 1
    vocab = 64
    assert other < vocab

    tokens = np.load(src / "tokens.npy", mmap_mode="r", allow_pickle=False)
    pal = np.load(src / "palette.npy", allow_pickle=False)
    objects = json.load(open(src / "objects.json"))
    m = remap(pal, small).astype(np.uint16)
    start = np.array([char_id.get(head_class(s), other) for s in objects], dtype=np.uint16)
    is_char = start != other

    # Hold out 1% of sprites (whole sprites, before mirroring and repeats) for validation.
    rng = np.random.default_rng(0)
    val = rng.random(len(objects)) < 0.01

    out = out_root / f"vocab-{vocab}"
    out.mkdir(parents=True, exist_ok=True)
    n_train = n_val = 0
    with open(out / "train.bin", "wb") as ft, open(out / "val.bin", "wb") as fv:
        for a in range(0, len(objects), CHUNK):
            b = min(a + CHUNK, len(objects))
            px = m[np.asarray(tokens[a:b])]                     # (n, 256) small palette
            seq = np.concatenate([start[a:b, None], px,
                                  np.full((b - a, 1), eot, np.uint16)], axis=1)
            v = val[a:b]
            seq[v].tofile(fv)
            n_val += int(v.sum())
            train = [seq[~v]]
            c = is_char[a:b] & ~v
            mirror = seq[c].copy()
            mirror[:, 1:257] = mirror[:, 1:257].reshape(-1, 16, 16)[:, :, ::-1].reshape(-1, 256)
            # Character sprites: CHAR_REPEAT copies of each view (the original is already
            # in seq once, so add CHAR_REPEAT - 1 more of it).
            train += [seq[c]] * (CHAR_REPEAT - 1) + [mirror] * CHAR_REPEAT
            chunk = np.concatenate(train)
            chunk = chunk[rng.permutation(len(chunk))]
            chunk.tofile(ft)
            n_train += len(chunk)
            print(f"  {b:,} sprites read, {n_train:,} training sequences", flush=True)

    json.dump({"type": "sprite16", "palette": [[0, 0, 0]] + small.tolist(), "transparent": 0,
               "characters": char_id, "other": other, "eot": eot, "vocab": vocab,
               "width": 16, "height": 16},
              open(out / "tokenizer.json", "w"), indent=1)
    chars = int(is_char.sum())
    print(f"train {n_train:,} sequences ({chars:,} character sprites x {2 * CHAR_REPEAT}), "
          f"val {n_val:,}, other token {other}")


if __name__ == "__main__":
    main()
