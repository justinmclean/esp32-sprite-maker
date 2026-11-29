#!/usr/bin/env python3
"""Drop character sprites that don't look like their character, for the fine-tune.

The atlas's character labels come from AI-written captions, and some are wrong or vague
(a "goblin" that is a knight in green). A small classifier (the one in eval_sprites.py)
scores every training sprite, and sprites it can't tell are their labelled character are
left out. Scores are out-of-fold: each sprite is scored by classifiers trained on the
other four fifths, never on itself, with a sprite and its mirror image kept together.

    $ESP32AI/.venv/bin/python training/filter_sprites.py $ESP32AI/data/sprites32/vocab-64 \
        $ESP32AI/data/sprites32-clean/vocab-64 [--keep 0.5]

--keep is the lowest probability of its own label a sprite needs to stay in. --balance
then evens out the characters (each gets a share in proportion to the square root of its
count, rare ones repeated), so the short fine-tune sees enough goblins as well as dragons.
--scores reuses the scores.npy an earlier run wrote. Validation sprites are copied
unchanged, so validation loss stays comparable between runs.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_sprites import Classifier  # noqa: E402

FOLDS = 5


def fit(X, Y, n_colours, n_classes, seed):
    torch.manual_seed(seed)
    clf = Classifier(n_colours, n_classes)
    opt = torch.optim.Adam(clf.parameters(), 1e-3)
    for epoch in range(4):
        perm = torch.randperm(len(X))
        for a in range(0, len(X), 256):
            b = perm[a:a + 256]
            loss = nn.functional.cross_entropy(clf(X[b]), Y[b])
            opt.zero_grad(); loss.backward(); opt.step()
    return clf.eval()


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    keep = float(sys.argv[sys.argv.index("--keep") + 1]) if "--keep" in sys.argv else 0.5
    import json
    lay = json.load(open(src / "tokenizer.json"))
    names = list(lay["characters"])
    ids = [lay["characters"][n] for n in names]
    seqs = np.fromfile(src / "train.bin", dtype=np.uint16).reshape(-1, 258)
    px = seqs[:, 1:257].astype(np.uint8)
    label = np.searchsorted(ids, seqs[:, 0])

    # Group each sprite with its mirror image: same key for both, so they share a fold.
    mirror = px.reshape(-1, 16, 16)[:, :, ::-1].reshape(-1, 256)
    key = [min(a.tobytes(), b.tobytes()) for a, b in zip(px, mirror)]
    _, group = np.unique(np.array(key, dtype=object), return_inverse=True)
    fold = np.random.default_rng(0).integers(0, FOLDS, group.max() + 1)[group]

    X, Y = torch.from_numpy(px), torch.from_numpy(label)
    prob = np.zeros(len(px), np.float32)
    if "--scores" in sys.argv:
        prob = np.load(sys.argv[sys.argv.index("--scores") + 1])
    for k in range(0 if "--scores" in sys.argv else FOLDS):
        tr, te = fold != k, fold == k
        clf = fit(X[tr], Y[tr], len(lay["palette"]), len(names), seed=k)
        with torch.no_grad():
            p = torch.softmax(clf(X[te]), 1).numpy()
        prob[te] = p[np.arange(te.sum()), label[te]]
        print(f"  fold {k + 1}/{FOLDS}: held-out accuracy {(p.argmax(1) == label[te]).mean():.0%}", flush=True)

    kept = prob >= keep
    print(f"\nkeep sprites whose own label scores at least {keep:.2f}")
    print(f"{'character':10}{'before':>8}{'after':>8}{'kept':>7}")
    for ci, n in enumerate(names):
        a, b = (label == ci).sum(), (kept & (label == ci)).sum()
        print(f"{n:10}{a:8}{b:8}{b / a:7.0%}")
    print(f"{'all':10}{len(px):8}{kept.sum():8}{kept.mean():7.0%}")

    rows = np.flatnonzero(kept)
    if "--balance" in sys.argv:
        rng = np.random.default_rng(1)
        cnt = np.array([(label[rows] == ci).sum() for ci in range(len(names))])
        target = np.round(len(rows) * np.sqrt(cnt) / np.sqrt(cnt).sum()).astype(int)
        parts = [rng.choice(rows[label[rows] == ci], t, replace=t > c) for ci, (c, t) in enumerate(zip(cnt, target))]
        rows = rng.permutation(np.concatenate(parts))
        print("balanced: " + ", ".join(f"{n} {t}" for n, t in zip(names, target)))

    dst.mkdir(parents=True, exist_ok=True)
    seqs[rows].tofile(dst / "train.bin")
    shutil.copy(src / "val.bin", dst / "val.bin")
    shutil.copy(src / "tokenizer.json", dst / "tokenizer.json")
    np.save(dst / "scores.npy", prob)
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
