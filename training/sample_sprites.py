#!/usr/bin/env python3
"""Generate sprites from a trained model on the CPU and save them as a PNG grid.

One row per character type, N sprites per row, drawn as the device would: the
character token, then 256 pixels sampled one at a time.

    cd $ESP32AI && PYTHONPATH=src .venv/bin/python \
        <repo>/training/sample_sprites.py runs/<run>.pt \
        data/sprites32/vocab-64/tokenizer.json out.png
"""
import argparse
import json
import resource
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from palette import render, write_png  # noqa: E402
from model import Config, TinyLM  # noqa: E402


def rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**30 if sys.platform == "darwin" else r / 2**20


@torch.no_grad()
def draw(model, first, n_pix, temperature, top_k, max_gb, allowed):
    idx = first
    for _ in range(n_pix):
        logits = model(idx[:, -model.cfg.seq_len:])[0][:, -1, :] / temperature
        logits[:, ~allowed] = -float("inf")           # pixels only, no character tokens
        if top_k:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -float("inf")
        idx = torch.cat([idx, torch.multinomial(torch.softmax(logits, -1), 1)], 1)
        if rss_gb() > max_gb:
            raise SystemExit(f"stopped: memory use passed {max_gb} GB")
    return idx[:, 1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("layout")
    ap.add_argument("out")
    ap.add_argument("-n", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-gb", type=float, default=3.0)
    ap.add_argument("--hide", nargs="*", default=["monster"], help="characters to leave out (as the picker does)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    ck = torch.load(args.run, map_location="cpu", weights_only=False)
    model = TinyLM(Config(**ck["cfg"])).eval()
    model.load_state_dict(ck["state"])
    lay = json.load(open(args.layout))
    pal = np.array(lay["palette"], dtype=np.uint8)
    allowed = torch.zeros(lay["vocab"], dtype=torch.bool)
    allowed[: len(pal)] = True

    strips = []
    for name, tid in lay["characters"].items():
        if name in args.hide:
            continue
        first = torch.full((args.n, 1), tid, dtype=torch.long)
        px = draw(model, first, 256, args.temperature, args.top_k, args.max_gb, allowed).numpy()
        strips.append(render(px, pal.copy()))
        print(name, flush=True)
    bar = np.full((4, strips[0].shape[1], 3), 255, np.uint8)
    write_png(args.out, np.concatenate(sum([[s, bar] for s in strips], []), axis=0))
    print(f"{args.out}  peak memory {rss_gb():.2f} GB")


if __name__ == "__main__":
    main()
