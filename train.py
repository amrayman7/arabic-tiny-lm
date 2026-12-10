#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A tiny character-level Transformer language model, written from scratch in NumPy.

No pretrained weights, no API calls, no deep-learning framework: every forward pass,
every gradient and the Adam optimizer are implemented by hand below.

Corpus: Tatoeba Arabic sentences (CC BY 2.0 FR), https://tatoeba.org
        68k short sentences, ~2.8M characters.

Usage
-----
  python3 train.py prep                      # build vocab + token stream from the corpus
  python3 train.py gradcheck                 # numeric check of the hand-written gradients
  python3 train.py train --minutes 2         # train for a wall-clock budget, checkpointing
  python3 train.py sample --ckpt ckpt_XXXX.npz --prompt "ال" --n 200

Everything is resumable: train again and it picks up from the last checkpoint.
"""

import argparse
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
CORPUS = os.path.join(HERE, "ara_sentences.tsv")


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
def read_sentences(path=CORPUS, min_len=8, max_len=120):
    seen, out = set(), []
    with open(path, encoding="utf-8") as f:
        for row in f:
            parts = row.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            s = parts[2].strip()
            if not (min_len <= len(s) <= max_len):
                continue
            if s in seen:
                continue
            seen.add(s)
            out.append(s)
    return out


def prep(args):
    os.makedirs(DATA, exist_ok=True)
    lines = read_sentences()
    counts = {}
    for s in lines:
        for ch in s:
            counts[ch] = counts.get(ch, 0) + 1
    chars = [c for c, n in sorted(counts.items(), key=lambda kv: -kv[1]) if n >= args.min_char_count]
    itos = ["\n"] + sorted(chars)          # 0 is the sentence separator
    stoi = {c: i for i, c in enumerate(itos)}
    text = "\n".join(lines) + "\n"
    ids = np.array([stoi.get(ch, 0) for ch in text], dtype=np.int32)
    with open(os.path.join(DATA, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(itos, f, ensure_ascii=False)
    ids.tofile(os.path.join(DATA, "tokens.bin"))
    print(f"sentences {len(lines)}  chars {len(text)}  vocab {len(itos)}  tokens {ids.size}")
    print("vocab:", "".join(itos[1:]))


def load_tokens():
    ids = np.fromfile(os.path.join(DATA, "tokens.bin"), dtype=np.int32)
    with open(os.path.join(DATA, "vocab.json"), encoding="utf-8") as f:
        itos = json.load(f)
    return ids, itos


def load_heldout():
    """The fixed 2% of the original Tatoeba stream, never trained on."""
    path = os.path.join(DATA, "heldout.bin")
    if not os.path.exists(path):
        return None
    return np.fromfile(path, dtype=np.int32)


# --------------------------------------------------------------------------------------
# layers (forward + hand-written backward)
# --------------------------------------------------------------------------------------
def layernorm_f(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xh = (x - mu) * inv
    return xh * g + b, (xh, inv, g)


def layernorm_b(dout, cache):
    xh, inv, g = cache
    n = dout.shape[-1]
    dg = (dout * xh).reshape(-1, n).sum(0)
    db = dout.reshape(-1, n).sum(0)
    dxh = dout * g
    dx = (inv / n) * (n * dxh - dxh.sum(-1, keepdims=True) - xh * (dxh * xh).sum(-1, keepdims=True))
    return dx, dg, db


GELU_C = 0.7978845608028654


def gelu_f(x):
    u = GELU_C * (x + 0.044715 * x ** 3)
    t = np.tanh(u)
    return 0.5 * x * (1.0 + t), t


def gelu_b(dout, x, t):
    du = GELU_C * (1.0 + 3 * 0.044715 * x ** 2)
    dy = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * du
    return dout * dy


# --------------------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------------------
def init_params(cfg, rng):
    V, C, L, H, F, T = cfg["V"], cfg["C"], cfg["L"], cfg["H"], cfg["F"], cfg["T"]
    p = {"wte": rng.normal(0, 0.02, (V, C)), "wpe": rng.normal(0, 0.01, (T, C))}
    for l in range(L):
        p[f"Wqkv{l}"] = rng.normal(0, 0.02, (C, 3 * C))
        p[f"bqkv{l}"] = np.zeros(3 * C)
        p[f"Wp{l}"] = rng.normal(0, 0.02 * math.sqrt(2 * L), (C, C))
        p[f"bp{l}"] = np.zeros(C)
        p[f"W1{l}"] = rng.normal(0, 0.02, (C, F))
        p[f"b1{l}"] = np.zeros(F)
        p[f"W2{l}"] = rng.normal(0, 0.02 * math.sqrt(2 * L), (F, C))
        p[f"b2{l}"] = np.zeros(C)
        p[f"g1{l}"] = np.ones(C)
        p[f"bln1{l}"] = np.zeros(C)
        p[f"g2{l}"] = np.ones(C)
        p[f"bln2{l}"] = np.zeros(C)
    p["gf"] = np.ones(C)
    p["blnf"] = np.zeros(C)
    return p


def n_params(cfg):
    V, C, L, F = cfg["V"], cfg["C"], cfg["L"], cfg["F"]
    per_layer = 3 * C * C + 3 * C + C * C + C + 2 * C * F + F + C + 4 * C
    return V * C + cfg["T"] * C + L * per_layer + 2 * C


def forward(p, idx, cfg):
    B, T = idx.shape
    C, L, H = cfg["C"], cfg["L"], cfg["H"]
    D = C // H
    mask = np.tril(np.ones((T, T), dtype=bool))
    x = p["wte"][idx] + p["wpe"][:T]
    cache = {"idx": idx, "blocks": []}
    for l in range(L):
        x_in = x
        h, ln1c = layernorm_f(x, p[f"g1{l}"], p[f"bln1{l}"])
        qkv = h @ p[f"Wqkv{l}"] + p[f"bqkv{l}"]
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(B, T, H, D).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, H, D).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, H, D).transpose(0, 2, 1, 3)
        scores = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(D)
        scores = np.where(mask, scores, -1e30)
        scores = scores - scores.max(-1, keepdims=True)
        e = np.exp(scores)
        att = e / e.sum(-1, keepdims=True)
        y = (att @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
        a = y @ p[f"Wp{l}"] + p[f"bp{l}"]
        x = x + a
        x_mid = x
        h2, ln2c = layernorm_f(x, p[f"g2{l}"], p[f"bln2{l}"])
        pre = h2 @ p[f"W1{l}"] + p[f"b1{l}"]
        act, tanh_u = gelu_f(pre)
        m = act @ p[f"W2{l}"] + p[f"b2{l}"]
        x = x + m
        cache["blocks"].append(dict(x_in=x_in, ln1c=ln1c, h=h, q=q, k=k, v=v, att=att,
                                    y=y, ln2c=ln2c, h2=h2, pre=pre, act=act, tanh_u=tanh_u))
    xf, lnfc = layernorm_f(x, p["gf"], p["blnf"])
    logits = xf @ p["wte"].T          # weight tying: output projection = embedding matrix
    cache["lnfc"] = lnfc
    cache["xf"] = xf
    return logits, cache


def backward(p, cache, dlogits, cfg):
    B, T = cache["idx"].shape
    C, L, H = cfg["C"], cfg["L"], cfg["H"]
    D = C // H
    g = {}
    V = p["wte"].shape[0]

    g["wte"] = dlogits.reshape(-1, V).T @ cache["xf"].reshape(-1, C)
    dxf = dlogits @ p["wte"]
    dx, g["gf"], g["blnf"] = layernorm_b(dxf, cache["lnfc"])
    g["wpe"] = np.zeros_like(p["wpe"])

    for l in reversed(range(L)):
        c = cache["blocks"][l]
        dm = dx
        g[f"W2{l}"] = c["act"].reshape(-1, cfg["F"]).T @ dm.reshape(-1, C)
        g[f"b2{l}"] = dm.reshape(-1, C).sum(0)
        dact = dm @ p[f"W2{l}"].T
        dpre = gelu_b(dact, c["pre"], c["tanh_u"])
        g[f"W1{l}"] = c["h2"].reshape(-1, C).T @ dpre.reshape(-1, cfg["F"])
        g[f"b1{l}"] = dpre.reshape(-1, cfg["F"]).sum(0)
        dh2 = dpre @ p[f"W1{l}"].T
        dx_mid = dm
        dx_ln2, g[f"g2{l}"], g[f"bln2{l}"] = layernorm_b(dh2, c["ln2c"])
        dx_mid = dx_mid + dx_ln2

        da = dx_mid
        g[f"Wp{l}"] = c["y"].reshape(-1, C).T @ da.reshape(-1, C)
        g[f"bp{l}"] = da.reshape(-1, C).sum(0)
        dy = (da @ p[f"Wp{l}"].T).reshape(B, T, H, D).transpose(0, 2, 1, 3)
        datt = dy @ c["v"].transpose(0, 1, 3, 2)
        dv = c["att"].transpose(0, 1, 3, 2) @ dy
        ds = c["att"] * (datt - (datt * c["att"]).sum(-1, keepdims=True))
        dq = (ds @ c["k"]) / math.sqrt(D)
        dk = (ds.transpose(0, 1, 3, 2) @ c["q"]) / math.sqrt(D)
        dq = dq.transpose(0, 2, 1, 3).reshape(B, T, C)
        dk = dk.transpose(0, 2, 1, 3).reshape(B, T, C)
        dv = dv.transpose(0, 2, 1, 3).reshape(B, T, C)
        dqkv = np.concatenate([dq, dk, dv], axis=-1)
        g[f"Wqkv{l}"] = c["h"].reshape(-1, C).T @ dqkv.reshape(-1, 3 * C)
        g[f"bqkv{l}"] = dqkv.reshape(-1, 3 * C).sum(0)
        dh = dqkv @ p[f"Wqkv{l}"].T
        dx_ln1, g[f"g1{l}"], g[f"bln1{l}"] = layernorm_b(dh, c["ln1c"])
        dx = dx_mid + dx_ln1

    g["wpe"][:T] = dx.sum(0)
    np.add.at(g["wte"], cache["idx"].reshape(-1), dx.reshape(-1, C))
    return g


def loss_and_grads(p, x, y, cfg):
    logits, cache = forward(p, x, cfg)
    B, T, V = logits.shape
    shifted = logits - logits.max(-1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / ex.sum(-1, keepdims=True)
    n = B * T
    loss = -np.log(probs.reshape(-1, V)[np.arange(n), y.reshape(-1)] + 1e-12).mean()
    dlogits = probs
    dlogits.reshape(-1, V)[np.arange(n), y.reshape(-1)] -= 1.0
    dlogits /= n
    return loss, backward(p, cache, dlogits, cfg)


# --------------------------------------------------------------------------------------
# gradient check
# --------------------------------------------------------------------------------------
def gradcheck(args):
    rng = np.random.default_rng(0)
    cfg = dict(V=13, C=8, L=2, H=2, F=16, T=6)
    p = init_params(cfg, rng)
    # make the check meaningful: perturb norms away from their trivial init values
    for k in p:
        p[k] = p[k] + rng.normal(0, 0.1, p[k].shape)
    x = rng.integers(0, cfg["V"], (2, cfg["T"]))
    y = rng.integers(0, cfg["V"], (2, cfg["T"]))
    loss, g = loss_and_grads(p, x, y, cfg)
    eps = 1e-5
    worst = 0.0
    checked = 0
    for name in sorted(p):
        flat = p[name].reshape(-1)
        idxs = rng.choice(flat.size, size=min(6, flat.size), replace=False)
        for i in idxs:
            old = flat[i]
            flat[i] = old + eps
            lp, _ = loss_and_grads(p, x, y, cfg)
            flat[i] = old - eps
            lm, _ = loss_and_grads(p, x, y, cfg)
            flat[i] = old
            num = (lp - lm) / (2 * eps)
            ana = g[name].reshape(-1)[i]
            denom = max(1e-8, abs(num) + abs(ana))
            rel = abs(num - ana) / denom
            worst = max(worst, rel)
            checked += 1
            if rel > 1e-4:
                print(f"  MISMATCH {name}[{i}] num={num:.6e} ana={ana:.6e} rel={rel:.2e}")
    print(f"gradcheck: {checked} params checked, worst relative error {worst:.3e}")
    print("PASS" if worst < 1e-4 else "FAIL")


# --------------------------------------------------------------------------------------
# optimizer
# --------------------------------------------------------------------------------------
class Adam:
    def __init__(self, params, lr, b1=0.9, b2=0.99, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads, lr):
        self.t += 1
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        for k in params:
            gk = grads[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * gk
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * gk * gk
            params[k] -= lr * (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + self.eps)


def clip_global_norm(grads, max_norm):
    total = math.sqrt(sum(float((g * g).sum()) for g in grads.values()))
    if total > max_norm:
        s = max_norm / (total + 1e-12)
        for k in grads:
            grads[k] *= s
    return total


# --------------------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------------------
def save_ckpt(path, p, adam, step, cfg):
    np.savez(path, step=step, **{f"p__{k}": v for k, v in p.items()},
             **{f"m__{k}": v for k, v in adam.m.items()},
             **{f"v__{k}": v for k, v in adam.v.items()},
             cfg=json.dumps(cfg), adam_t=adam.t)


def load_ckpt(path):
    z = np.load(path)
    cfg = json.loads(str(z["cfg"]))
    p = {k[3:]: z[k] for k in z.files if k.startswith("p__")}
    return p, z, cfg


def get_batch(ids, rng, B, T):
    off = rng.integers(0, ids.size - T - 1, size=B)
    x = np.stack([ids[o:o + T] for o in off])
    y = np.stack([ids[o + 1:o + T + 1] for o in off])
    return x, y


def ce_loss(logits, y):
    V = logits.shape[-1]
    shifted = logits - logits.max(-1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / ex.sum(-1, keepdims=True)
    n = y.size
    return -np.log(probs.reshape(-1, V)[np.arange(n), y.reshape(-1)] + 1e-12).mean()


def eval_loss(p, ids, cfg, B=16, iters=8, seed=1234):
    """Held-out loss: same fixed batches every time, so rounds are comparable."""
    rng = np.random.default_rng(seed)
    tot = 0.0
    for _ in range(iters):
        x, y = get_batch(ids, rng, B, cfg["T"])
        logits, _ = forward(p, x, cfg)
        tot += float(ce_loss(logits, y))
    return tot / iters


def lr_at(step, total, lr_max, lr_min, warmup):
    if step <= warmup:
        return lr_max * step / max(1, warmup)
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * prog))


def restore_adam(p, z, lr):
    adam = Adam(p, lr)
    if any(k.startswith("m__") for k in z.files):
        adam.m = {k[3:]: z[k] for k in z.files if k.startswith("m__")}
        adam.v = {k[3:]: z[k] for k in z.files if k.startswith("v__")}
        adam.t = int(z["adam_t"])
    return adam


def train_steps(p, adam, cfg, ids, n_steps, B, lr_max, lr_min, warmup, rng,
                log_path=None, tag="", log_every=10, step0=0, total=None):
    T = cfg["T"]
    losses = []
    for i in range(1, n_steps + 1):
        x, y = get_batch(ids, rng, B, T)
        loss, grads = loss_and_grads(p, x, y, cfg)
        gn = clip_global_norm(grads, 1.0)
        lr = lr_at(step0 + i, total or n_steps, lr_max, lr_min, warmup)
        adam.step(p, grads, lr)
        losses.append(float(loss))
        if log_path and (i % log_every == 0 or i == 1):
            with open(log_path, "a") as f:
                f.write(json.dumps({"tag": tag, "step": i, "loss": float(loss),
                                    "lr": lr, "grad_norm": gn}) + "\n")
    tail = losses[-10:] if losses else [float("nan")]
    return losses, sum(tail) / len(tail)


def train(args):
    ids, itos = load_tokens()
    cfg = dict(V=len(itos), C=args.C, L=args.L, H=args.H, F=args.F, T=args.T)
    rng = np.random.default_rng(args.seed)
    ckpts = sorted(f for f in os.listdir(HERE)
                   if f.startswith("ckpt_") and f.endswith(".npz") and f[5].isdigit())
    if ckpts and not args.fresh:
        last = os.path.join(HERE, ckpts[-1])
        p, z, cfg = load_ckpt(last)
        adam = restore_adam(p, z, args.lr)
        start = int(z["step"])
        print(f"resumed from {last} at step {start}")
    else:
        p = init_params(cfg, rng)
        adam = Adam(p, args.lr)
        start = 0
        print(f"fresh model: {n_params(cfg):,} parameters, vocab {cfg['V']}, "
              f"C={cfg['C']} L={cfg['L']} H={cfg['H']} block={cfg['T']}")

    if args.dtype == "float32":
        p = {k: v.astype(np.float32) for k, v in p.items()}
        adam.m = {k: v.astype(np.float32) for k, v in adam.m.items()}
        adam.v = {k: v.astype(np.float32) for k, v in adam.v.items()}
        print("params cast to float32", flush=True)

    t0 = time.time()
    losses_path = os.path.join(HERE, "losses.jsonl")
    val_path = os.path.join(HERE, "val_log.jsonl")
    held = load_heldout()
    if held is not None:
        print(f"train tokens {ids.size:,}  held-out tokens {held.size:,}", flush=True)
    best = [float("inf"), ""]
    done = start
    while done < args.steps and (time.time() - t0) < args.minutes * 60:
        chunk = min(args.chunk, args.steps - done)
        _, avg = train_steps(p, adam, cfg, ids, chunk, args.B, args.lr, args.lr * 0.05,
                             max(50, args.steps // 50), rng, losses_path, tag="base",
                             log_every=10, step0=done, total=args.steps)
        done += chunk
        name = f"ckpt_{done:05d}.npz"
        save_ckpt(os.path.join(HERE, name), p, adam, done, cfg)
        sps = (done - start) / max(1e-9, time.time() - t0)
        msg = (f"step {done:5d}  loss(last10) {avg:.3f}  {sps:.2f} steps/s  "
               f"{time.time() - t0:.0f}s")
        if held is not None:
            vl = eval_loss(p, held, cfg, B=16, iters=8, seed=1234)
            with open(val_path, "a") as f:
                f.write(json.dumps({"step": done, "train": avg, "val": vl}) + "\n")
            if vl < best[0]:
                best = [vl, name]
            msg += f"  held-out {vl:.4f}  (best {best[0]:.4f} {best[1]})"
        print(msg, flush=True)
    print(f"stopped at step {done}; checkpoint saved. wall {time.time() - t0:.0f}s")


def loop(args):
    """Unattended train -> evaluate -> adjust -> retrain loop.

    Each round starts from the best checkpoint so far, trains a block of steps,
    measures held-out loss on text the model never trained on, and keeps the
    result only if held-out loss actually improved. If it did not, the round is
    thrown away and the learning rate is halved. Two rounds in a row with no
    improvement ends the loop: that is the plateau.
    """
    ids, itos = load_tokens()
    split = int(ids.size * 0.98)
    tr, va = ids[:split], ids[split:]
    state_path = os.path.join(HERE, "loop_state.json")
    log_jsonl = os.path.join(HERE, "loop_log.jsonl")
    log_md = os.path.join(HERE, "loop_log.md")
    t0 = time.time()

    if os.path.exists(state_path) and not args.fresh:
        state = json.load(open(state_path))
        p, z, cfg = load_ckpt(os.path.join(HERE, state["best_ckpt"]))
        adam = restore_adam(p, z, state["lr"])
        print(f"resuming loop: round {state['round']}, lr {state['lr']:.2e}, "
              f"best held-out {state['best_val']:.4f}")
    else:
        base = args.init_ckpt or sorted(
            (f for f in os.listdir(HERE) if f.startswith("ckpt_") and f.endswith(".npz")),
            key=lambda f: int(f[5:-4]))[-1]
        p, z, cfg = load_ckpt(os.path.join(HERE, base))
        adam = restore_adam(p, z, args.lr)
        best_val = eval_loss(p, va, cfg)
        state = dict(round=0, lr=args.lr, steps=args.steps, best_val=best_val,
                     best_ckpt=base, no_improve=0, reason="", history=[])
        print(f"loop start from {base}: held-out loss {best_val:.4f}, lr {args.lr:.2e}")
        with open(log_md, "w") as f:
            f.write("# Self-training loop log\n\n")
            f.write(f"start: from `{base}`, held-out loss **{best_val:.4f}**\n\n")
            f.write("| round | lr | steps | train loss (last 10) | held-out before | held-out after | kept? |\n")
            f.write("|---|---|---|---|---|---|---|\n")

    while True:
        if state["round"] >= args.max_rounds:
            state["reason"] = f"round cap ({args.max_rounds}) reached"
            break
        if state["no_improve"] >= args.patience:
            state["reason"] = f"plateau: {args.patience} rounds with no held-out improvement"
            break
        est = state["steps"] * 0.30
        if (time.time() - t0) + est > args.max_minutes * 60:
            state["reason"] = f"time cap ({args.max_minutes} min) reached"
            break

        rnd = state["round"] + 1
        p, z, cfg = load_ckpt(os.path.join(HERE, state["best_ckpt"]))
        adam = restore_adam(p, z, state["lr"])
        before = state["best_val"]
        rng = np.random.default_rng(1000 + rnd)
        _, avg = train_steps(p, adam, cfg, tr, state["steps"], args.B, state["lr"],
                             state["lr"] * 0.1, max(10, state["steps"] // 20), rng,
                             os.path.join(HERE, "losses.jsonl"), tag=f"loop_round_{rnd}")
        after = eval_loss(p, va, cfg)
        improved = after < before - 1e-4
        sample = sample_text(p, itos, cfg, "", n=160, temperature=0.8, top_k=40,
                             seed=rnd)
        state["round"] = rnd
        if improved:
            name = f"ckpt_loop_{rnd:02d}.npz"
            save_ckpt(os.path.join(HERE, name), p, adam, int(z["step"]) + state["steps"], cfg)
            state["best_ckpt"] = name
            state["best_val"] = after
            state["no_improve"] = 0
            state["steps"] = min(int(state["steps"] * 1.2), args.max_steps)
            decision = f"kept (held-out {before:.4f} -> {after:.4f}), steps -> {state['steps']}"
        else:
            state["no_improve"] += 1
            old_lr = state["lr"]
            state["lr"] = max(args.min_lr, state["lr"] * 0.5)
            decision = (f"rejected (held-out {before:.4f} -> {after:.4f}), "
                        f"lr {old_lr:.1e} -> {state['lr']:.1e}")
        rec = dict(round=rnd, lr=state["lr"], steps=state["steps"], train_loss=avg,
                   val_before=before, val_after=after, improved=bool(improved),
                   kept_ckpt=state["best_ckpt"], decision=decision, sample=sample,
                   elapsed_min=round((time.time() - t0) / 60, 1))
        state["history"].append(rec)
        with open(log_jsonl, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        with open(log_md, "a") as f:
            f.write(f"| {rnd} | {rec['lr']:.1e} | {rec['steps']} | {avg:.3f} | {before:.4f} | "
                    f"{after:.4f} | {'yes' if improved else 'no'} |\n")
        json.dump(state, open(state_path, "w"), ensure_ascii=False, indent=1)
        print(f"round {rnd}: train {avg:.3f}  held-out {before:.4f} -> {after:.4f}  "
              f"{decision}  [{time.time() - t0:.0f}s]", flush=True)
        print("  sample:", sample.replace("\n", " ")[:120], flush=True)

    state["reason"] = state.get("reason") or "done"
    json.dump(state, open(state_path, "w"), ensure_ascii=False, indent=1)
    with open(log_md, "a") as f:
        f.write(f"\n**loop stopped**: {state['reason']}. "
                f"best held-out loss **{state['best_val']:.4f}** "
                f"from `{state['best_ckpt']}`, {state['round']} rounds, "
                f"{(time.time() - t0) / 60:.1f} min this run.\n")
    print(f"loop stopped: {state['reason']}; best held-out {state['best_val']:.4f}; "
          f"best ckpt {state['best_ckpt']}")


# --------------------------------------------------------------------------------------
# sampling
# --------------------------------------------------------------------------------------
def sample_text(p, itos, cfg, prompt, n=200, temperature=0.8, top_k=40, seed=0, greedy=False):
    stoi = {c: i for i, c in enumerate(itos)}
    T = cfg["T"]
    ctx = [stoi.get(c, 0) for c in prompt] or [0]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        window = ctx[-T:]
        idx = np.array([window], dtype=np.int64)
        logits, _ = forward(p, idx, cfg)
        logit_row = logits[0, -1] / max(1e-6, temperature)
        if greedy:
            nxt = int(np.argmax(logit_row))
        else:
            if top_k:
                kth = np.sort(logit_row)[-top_k]
                logit_row = np.where(logit_row < kth, -1e30, logit_row)
            z = logit_row - logit_row.max()
            pr = np.exp(z)
            pr /= pr.sum()
            nxt = int(rng.choice(len(pr), p=pr))
        out.append(itos[nxt])
        ctx.append(nxt)
    return prompt + "".join(out)


def sample_cmd(args):
    p, z, cfg = load_ckpt(args.ckpt)
    _, itos = load_tokens()
    txt = sample_text(p, itos, cfg, args.prompt, n=args.n, temperature=args.temperature,
                      top_k=args.top_k, seed=args.seed)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prep")
    a.add_argument("--min-char-count", type=int, default=20)
    a.set_defaults(fn=prep)

    a = sub.add_parser("gradcheck")
    a.set_defaults(fn=gradcheck)

    a = sub.add_parser("train")
    a.add_argument("--minutes", type=float, default=2.0)
    a.add_argument("--steps", type=int, default=20000)
    a.add_argument("--B", type=int, default=24)
    a.add_argument("--T", type=int, default=64)
    a.add_argument("--C", type=int, default=128)
    a.add_argument("--L", type=int, default=2)
    a.add_argument("--H", type=int, default=4)
    a.add_argument("--F", type=int, default=512)
    a.add_argument("--lr", type=float, default=3e-3)
    a.add_argument("--seed", type=int, default=1337)
    a.add_argument("--chunk", type=int, default=400)
    a.add_argument("--fresh", action="store_true")
    a.add_argument("--dtype", default="float64")
    a.set_defaults(fn=train)

    a = sub.add_parser("loop")
    a.add_argument("--max-rounds", type=int, default=6)
    a.add_argument("--max-minutes", type=float, default=8.0)
    a.add_argument("--patience", type=int, default=2)
    a.add_argument("--steps", type=int, default=300)
    a.add_argument("--max-steps", type=int, default=800)
    a.add_argument("--B", type=int, default=24)
    a.add_argument("--lr", type=float, default=6e-4)
    a.add_argument("--min-lr", type=float, default=1e-4)
    a.add_argument("--init-ckpt", default="")
    a.add_argument("--fresh", action="store_true")
    a.set_defaults(fn=loop)

    a = sub.add_parser("sample")
    a.add_argument("--ckpt", required=True)
    a.add_argument("--prompt", default="")
    a.add_argument("--n", type=int, default=200)
    a.add_argument("--temperature", type=float, default=0.8)
    a.add_argument("--top-k", type=int, default=40)
    a.add_argument("--seed", type=int, default=0)
    a.set_defaults(fn=sample_cmd)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
