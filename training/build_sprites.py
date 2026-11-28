#!/usr/bin/env python3
"""Build sprite training files for the esp32-ai trainer from the Pixel Art Atlas.

Each sprite becomes one sequence:  <character> p0 p1 ... p255 <end>
  p = 0 transparent, 1..K a colour from the shared K-colour palette (palette.py)
  <character> = one token per character type, so the device can ask for a knight.
Sprites are also added mirrored left to right, which doubles the training set.

    python3 build_sprites.py data/atlas palette32.npy $ESP32AI/data/sprites32   (see prepare_data.sh)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from palette import CHARACTERS, head_class, remap  # noqa: E402


def main():
    src, pal_path, out_root = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    small = np.load(pal_path, allow_pickle=False)
    k = len(small)
    char_id = {c: k + 1 + i for i, c in enumerate(CHARACTERS)}
    eot = k + 1 + len(CHARACTERS)
    vocab = 64
    assert eot < vocab

    tokens = np.load(src / "tokens.npy", mmap_mode="r", allow_pickle=False)
    pal = np.load(src / "palette.npy", allow_pickle=False)
    objects = json.load(open(src / "objects.json"))
    split = np.load(src / "split.npy", allow_pickle=False)
    m = remap(pal, small)

    rows = {"train": [], "val": []}
    counts = {c: [0, 0] for c in CHARACTERS}
    for i, s in enumerate(objects):
        c = head_class(s)
        if c is None:
            continue
        part = "val" if split[i] == 1 else "train"
        px = m[np.asarray(tokens[i])].reshape(16, 16)
        views = [px] if part == "val" else [px, px[:, ::-1]]
        for v in views:
            rows[part].append(np.concatenate([[char_id[c]], v.ravel(), [eot]]))
        counts[c][part == "val"] += 1

    # Too few validation sprites in the atlas split: move a fixed 2% of training
    # sprites (both views together) into validation instead.
    rng = np.random.default_rng(0)
    train = np.array(rows["train"]).reshape(-1, 2, 258)
    order = rng.permutation(len(train))
    n_val = max(len(rows["val"]), len(train) // 50)
    val = np.concatenate([np.array(rows["val"]).reshape(-1, 258) if rows["val"] else np.zeros((0, 258)),
                          train[order[:n_val], 0]])
    train = train[order[n_val:]].reshape(-1, 258)
    train = train[rng.permutation(len(train))]

    out = out_root / f"vocab-{vocab}"
    out.mkdir(parents=True, exist_ok=True)
    train.astype(np.uint16).tofile(out / "train.bin")
    val.astype(np.uint16).tofile(out / "val.bin")
    # The trainer hashes tokenizer.json to tie a checkpoint to its token layout, so the
    # layout lives here: palette colours, character tokens and the end token.
    json.dump({"type": "sprite16", "palette": [[0, 0, 0]] + small.tolist(), "transparent": 0,
               "characters": char_id, "eot": eot, "vocab": vocab, "width": 16, "height": 16},
              open(out / "tokenizer.json", "w"), indent=1)
    print(f"train {len(train):,} sequences, val {len(val):,}, eot {eot}, vocab {vocab}")
    for c, (tr, va) in counts.items():
        print(f"  {c:9} {tr:5} sprites")


if __name__ == "__main__":
    main()
