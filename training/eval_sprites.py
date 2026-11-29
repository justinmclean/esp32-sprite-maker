#!/usr/bin/env python3
"""Two checks on a sprite model before publishing it.

1. Memorisation: look for copies of training sprites among generated ones, exact and
   near (few pixels different), against the character sprites of the same kind.
2. Consistency: a small classifier, trained on the real character sprites, scores how
   often a generated "knight" looks like a knight, per character.

    ./draw -n 125 -s 11 -r gen.bin          (host/draw.c: the device model and arithmetic)
    $ESP32AI/.venv/bin/python training/eval_sprites.py gen.bin $ESP32AI/data/sprites32/vocab-64
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sample_sprites as ss  # noqa: E402
from model import Config, TinyLM  # noqa: E402

PER_CHAR = 125          # sprites per character when generate() is used
NEAR = 13               # "near copy": at most 13 of 256 pixels different (5%)


def generate(run, lay, temperature=0.8):
    ck = torch.load(run, map_location="cpu", weights_only=False)
    model = TinyLM(Config(**ck["cfg"])).eval()
    model.load_state_dict(ck["state"])
    allowed = torch.zeros(lay["vocab"], dtype=torch.bool)
    allowed[: len(lay["palette"])] = True
    out = {}
    torch.manual_seed(11)
    for name, tid in lay["characters"].items():
        first = torch.full((PER_CHAR, 1), tid, dtype=torch.long)
        out[name] = ss.draw(model, first, 256, temperature, 0, 3.0, allowed).numpy().astype(np.uint8)
        print(f"  generated {name}", flush=True)
    return out


class Classifier(nn.Module):
    def __init__(self, n_colours, n_classes):
        super().__init__()
        self.emb = nn.Embedding(n_colours, 8)
        self.net = nn.Sequential(
            nn.Conv2d(8, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 16, 128), nn.ReLU(), nn.Linear(128, n_classes))

    def forward(self, px):                      # px: (N, 256) palette indices
        x = self.emb(px.long()).view(-1, 16, 16, 8).permute(0, 3, 1, 2)
        return self.net(x)


def read_generated(path, names):
    """host/draw.c -r output: per sprite, a character index then 256 pixel indices."""
    raw = np.fromfile(path, dtype=np.uint8).reshape(-1, 257)
    return {n: raw[raw[:, 0] == i, 1:] for i, n in enumerate(names)}


def main():
    gen_path, data = sys.argv[1], Path(sys.argv[2])
    lay = json.load(open(data / "tokenizer.json"))
    names = list(lay["characters"])
    ids = [lay["characters"][n] for n in names]
    seqs = np.fromfile(data / "train.bin", dtype=np.uint16).reshape(-1, 258)
    vseqs = np.fromfile(data / "val.bin", dtype=np.uint16).reshape(-1, 258)
    px, label = seqs[:, 1:257].astype(np.uint8), np.searchsorted(ids, seqs[:, 0])
    print(f"training sprites: {len(px):,} (with mirrored copies)")

    gen = read_generated(gen_path, names)
    gen = {n: g for n, g in gen.items() if len(g)}   # characters draw.c leaves out (monster)
    print(f"generated sprites: {sum(len(g) for g in gen.values()):,} from {gen_path}")

    # 1. Copies of training sprites, compared within the same character.
    print("\n== memorisation (closest training sprite of the same character)")
    total_exact = total_near = 0
    for ci, name in enumerate(names):
        if name not in gen:
            continue
        train = px[label == ci]
        g = gen[name]
        best = np.full(len(g), 256)
        for a in range(0, len(train), 4000):     # chunks keep memory small
            d = (g[:, None, :] != train[None, a:a + 4000, :]).sum(-1)
            best = np.minimum(best, d.min(1))
        exact, near = int((best == 0).sum()), int((best <= NEAR).sum())
        total_exact += exact
        total_near += near
        print(f"  {name:9} closest: median {int(np.median(best)):3} pixels different, "
              f"exact copies {exact}, near copies {near}")
    n = sum(len(g) for g in gen.values())
    print(f"  all: {total_exact} exact and {total_near} near copies in {n:,} sprites "
          f"({100 * total_near / n:.1f}%)")

    # 2. How often each generated character looks like that character.
    print("\n== consistency (a classifier trained on the real sprites)")
    torch.manual_seed(0)
    clf = Classifier(len(lay["palette"]), len(names))
    opt = torch.optim.Adam(clf.parameters(), 1e-3)
    X, Y = torch.from_numpy(px), torch.from_numpy(label)
    for epoch in range(4):
        perm = torch.randperm(len(X))
        for a in range(0, len(X), 256):
            b = perm[a:a + 256]
            loss = nn.functional.cross_entropy(clf(X[b]), Y[b])
            opt.zero_grad(); loss.backward(); opt.step()
    clf.eval()
    with torch.no_grad():
        vx = torch.from_numpy(vseqs[:, 1:257].astype(np.uint8))
        vy = np.searchsorted(ids, vseqs[:, 0])
        acc = (clf(vx).argmax(1).numpy() == vy).mean()
        print(f"  classifier accuracy on held-out real sprites: {acc:.0%} (the ceiling for the scores below)")
        for ci, name in enumerate(names):
            if name not in gen:
                continue
            pred = clf(torch.from_numpy(gen[name])).argmax(1).numpy()
            share = (pred == ci).mean()
            top = np.bincount(pred, minlength=len(names))
            top[ci] = 0
            print(f"  {name:9} looks like itself {share:4.0%}   most often mistaken for: {names[top.argmax()]}")


if __name__ == "__main__":
    main()
