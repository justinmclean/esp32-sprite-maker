#!/usr/bin/env python3
"""Export a trained sprite checkpoint to model/model.bin for the device.

Writes the same PLE int4 format as esp32-ai's research/tinystories/export.py (and
reuses its packing), so llm.h loads it unchanged. That exporter can't be used
directly: it reads the vocabulary size from a word tokenizer and checks the model
with token ids up to 1000, and the sprite model has 64 tokens.

    cd $ESP32AI && PYTHONPATH=src .venv/bin/python \
        <repo>/training/export_sprites.py runs/ple-sprites-ft-s0.pt \
        data/sprites32/vocab-64/tokenizer.json <repo>/firmware/model
"""
import json
import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import torch

# The esp32-ai checkout (justinmclean/esp32-ai, or slvDev's with esp32-ai.patch applied):
# $ESP32AI, or ~/esp32-ai.
ESP32AI = Path(os.environ.get("ESP32AI", Path.home() / "esp32-ai"))
sys.path.insert(0, str(ESP32AI))
sys.path.insert(0, str(ESP32AI / "src"))
from model import Config, TinyLM  # noqa: E402
from research.tinystories.export import (  # noqa: E402
    FLAG_TIED_HEAD, FORMAT_VERSION, GROUP, HEADER_BYTES, MAGIC, quant_pack, verify_tokenizer)


def main():
    run, layout_path, out_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    ck = torch.load(run, map_location="cpu", weights_only=False)
    cfg = Config(**ck["cfg"])
    if cfg.arm != "ple":
        raise SystemExit(f"{run} is arm={cfg.arm}; the device format is the PLE layout")
    verify_tokenizer(ck, layout_path, False)
    layout = json.load(open(layout_path))
    out_vocab = layout["vocab"]
    model = TinyLM(cfg)
    model.load_state_dict(ck["state"])
    sd = model.state_dict()

    # Same tensor order as export.py; the C reader binds them in this order.
    names = ["tok_emb.weight", "ple_model_proj.weight", "ple_proj_norm.weight", "ple_table.weight"]
    for i in range(cfg.n_layers):
        p = f"blocks.{i}."
        names += [p + n for n in ("attn_norm.weight", "attn.qkv.weight", "attn.proj.weight",
                                  "ffn_norm.weight", "ffn.gate.weight", "ffn.up.weight",
                                  "ffn.down.weight", "ple_gate.weight", "ple_proj.weight",
                                  "ple_norm.weight")]
    names.append("out_norm.weight")

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "model.bin"
    dq_sd = {k: v.clone() for k, v in sd.items()}
    with open(path, "wb") as f:
        f.write(struct.pack("<IIII", MAGIC, FORMAT_VERSION, HEADER_BYTES, FLAG_TIED_HEAD))
        f.write(struct.pack("<II", cfg.vocab_size, out_vocab))
        for v in [cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.ffn_hidden, cfg.ple_dim,
                  cfg.seq_len, GROUP]:
            f.write(struct.pack("<i", v))
        f.write(struct.pack("<f", cfg.rope_theta))
        for name in names:
            t = sd[name]
            if name.endswith("norm.weight"):
                f.write(t.contiguous().numpy().astype(np.float32).tobytes())
            else:
                packed, scales, dq = quant_pack(t)
                dq_sd[name] = dq
                f.write(struct.pack("<i", GROUP))
                f.write(packed.tobytes())
                f.write(scales.tobytes())
    shutil.copyfile(layout_path, out_dir / "tokenizer.json")
    print(f"wrote {path} ({os.path.getsize(path) / 1e6:.2f} MB), {len(names)} tensors, "
          f"vocab {out_vocab}")

    # How much int4 changes the model: next-pixel probabilities for a knight's first
    # row, full precision against the dequantised weights the device uses.
    if "head.weight" in dq_sd:
        dq_sd["head.weight"] = dq_sd["tok_emb.weight"]
    q = TinyLM(cfg)
    q.load_state_dict(dq_sd)
    ids = torch.tensor([[layout["characters"]["knight"]] + [0] * 16])
    with torch.no_grad():
        a = torch.softmax(model(ids)[0][0, :, :out_vocab], -1)
        b = torch.softmax(q(ids)[0][0, :, :out_vocab], -1)
    print(f"int4 check: largest probability change {float((a - b).abs().max()):.3f}")


if __name__ == "__main__":
    main()
