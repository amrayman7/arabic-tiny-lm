#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export a trained checkpoint to plain float32 weights the browser can load.

Writes web/model.bin (raw little-endian float32, tensors concatenated in the
order listed in web/model.json) and web/model.json (config, vocab, tensor
offsets). No framework, no pickle: just numbers, so the same file can be read
by the JavaScript engine in web/engine.js.

  python3 export_web.py --ckpt ckpt_02000.npz
"""
import argparse
import json
import os

import numpy as np

import train as T

ORDER_LAYER = ["Wqkv", "bqkv", "Wp", "bp", "W1", "b1", "W2", "b2",
               "g1", "bln1", "g2", "bln2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--outdir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs"))
    args = ap.parse_args()

    p, z, cfg = T.load_ckpt(args.ckpt)
    _, itos = T.load_tokens()
    os.makedirs(args.outdir, exist_ok=True)

    tensors, bufs, offset = [], [], 0

    def add(name, arr):
        nonlocal offset
        a = np.ascontiguousarray(arr, dtype=np.float32)
        tensors.append({"name": name, "shape": list(a.shape), "offset": offset})
        bufs.append(a.reshape(-1))
        offset += int(a.size)

    add("wte", p["wte"])
    add("wpe", p["wpe"])
    for l in range(cfg["L"]):
        for k in ORDER_LAYER:
            add(f"{k}{l}", p[f"{k}{l}"])
    add("gf", p["gf"])
    add("blnf", p["blnf"])

    flat = np.concatenate(bufs).astype("<f4")
    bin_path = os.path.join(args.outdir, "model.bin")
    flat.tofile(bin_path)
    meta = {"cfg": cfg, "vocab": itos, "tensors": tensors,
            "n_params": int(flat.size), "source_ckpt": os.path.basename(args.ckpt)}
    with open(os.path.join(args.outdir, "model.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    print(f"wrote {bin_path} ({flat.nbytes/1e6:.2f} MB, {flat.size:,} params) "
          f"and model.json ({len(tensors)} tensors) from {args.ckpt}")


if __name__ == "__main__":
    main()
