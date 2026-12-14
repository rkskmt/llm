# Measures the two problems that transformer-block.qmd answers with residual
# connections and LayerNorm, so the deck can show each problem before its fix.
#
#   python experiments_layernorm.py cheap
#       Seconds. (1) the deck's 10-layer Linear+ReLU stack: input-side gradient
#       with and without residual connections, over seeds and depths, with
#       PyTorch's default init and with He init; (2) one attention Head at
#       init: how its weights saturate when the input is scaled up, with and
#       without a LayerNorm in front.  -> data/runs/layernorm/cheap.json
#
#   python experiments_layernorm.py train --ln on|off --layers N --seed S
#                                         [--lr 1e-3] [--iters 2000]
#       Trains the course GPT (gpt.py, deck config) on data/neko.txt with or
#       without its three LayerNorms (ln1, ln2, ln_f replaced by Identity after
#       construction, so both arms start from the same weights for a seed).
#       Every EVAL_EVERY iters: train/val loss, and on a fixed probe batch the
#       residual-stream std entering each block, attention entropy, mean max
#       attention weight and max |score| per layer.  Every iter: batch loss and
#       total grad norm.  -> data/runs/layernorm/train_*.csv, iters/*.csv

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

from gpt_torch import GPT, Head

# measured with the PyTorch model (gpt_torch.py); the NumPy gpt.py computes the same


def get_batch(data, block_size, batch_size, generator):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x, y


@torch.no_grad()
def eval_loss(model, data, block_size, generator, n_batches=10):
    model.eval()
    losses = []
    for _ in range(n_batches):
        x, y = get_batch(data, block_size, 32, generator)
        logits = model(x)
        losses.append(F.cross_entropy(logits.view(-1, logits.shape[-1]), y.view(-1)).item())
    model.train()
    return sum(losses) / len(losses)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "runs" / "layernorm"
CFG = dict(n_embd=96, n_head=4, block_size=64)   # n_layer comes from --layers
BATCH = 32
EVAL_EVERY = 100


# ---------------------------------------------------------------- cheap part

def stack_grads(depth, seed, init):
    """Input-side gradient of a depth-layer Linear(16,16)+ReLU stack."""
    torch.manual_seed(seed)
    fs = [nn.Sequential(nn.Linear(16, 16), nn.ReLU()) for _ in range(depth)]
    if init == "he":
        for f in fs:
            nn.init.kaiming_normal_(f[0].weight, nonlinearity="relu")
            nn.init.zeros_(f[0].bias)
    x = torch.randn(1, 16)

    xa = x.clone().requires_grad_(True)
    h = xa
    for f in fs:
        h = f(h)
    h.sum().backward()

    xb = x.clone().requires_grad_(True)
    h = xb
    for f in fs:
        h = h + f(h)
    h.sum().backward()
    return xa.grad.abs().mean().item(), xb.grad.abs().mean().item()


@torch.no_grad()
def head_saturation(head, x):
    """Attention statistics of one Head for input x (1, T, C)."""
    T = x.shape[1]
    q, k = head.query(x), head.key(x)
    s = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
    s = s.masked_fill(head.tril[:T, :T] == 0, float("-inf"))
    w = F.softmax(s, dim=-1)[0, 8:]           # rows with at least 9 visible chars
    ent = -(w * torch.log(w.clamp_min(1e-12))).sum(-1)
    return {"mean_max_weight": round(w.max(-1).values.mean().item(), 4),
            "frac_rows_max_gt_0.9": round((w.max(-1).values > 0.9).float().mean().item(), 4),
            "mean_entropy": round(ent.mean().item(), 4),
            "uniform_entropy_mean": round(torch.log(torch.arange(9, T + 1).float()).mean().item(), 4)}


def cheap():
    torch.set_num_threads(1)
    res = {"residual_grad": {}, "head_saturation": {}}
    for init in ["default", "he"]:
        for depth in [1, 2, 4, 6, 8, 10, 15, 20]:
            rows = [stack_grads(depth, s, init) for s in range(10)]
            res["residual_grad"][f"{init}_depth{depth}"] = {
                "plain": [float(f"{a:.3g}") for a, _ in rows],
                "residual": [float(f"{b:.3g}") for _, b in rows],
                "plain_exact_zero": sum(a == 0.0 for a, _ in rows)}

    for seed in range(3):
        torch.manual_seed(seed)
        head = Head(96, 24, 64)
        ln = nn.LayerNorm(96)
        x = torch.randn(1, 64, 96)
        for c in [1, 2, 4, 8, 16]:
            res["head_saturation"][f"seed{seed}_scale{c}"] = {
                "raw": head_saturation(head, c * x),
                "layernorm_first": head_saturation(head, ln(c * x))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cheap.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


# ---------------------------------------------------------------- train part

@torch.no_grad()
def probe(model, xb, ln_on):
    """Residual-stream and attention statistics on one fixed batch."""
    model.eval()
    B, T = xb.shape
    x = model.tok_emb(xb) + model.pos_emb(torch.arange(T))
    stats = {}
    for i, blk in enumerate(model.blocks):
        stats[f"resid_std_L{i}"] = x.std().item()
        a = blk.ln1(x)
        ents, maxw, smax = [], [], []
        for h in blk.sa.heads:
            q, k = h.query(a), h.key(a)
            s = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
            s = s.masked_fill(h.tril[:T, :T] == 0, float("-inf"))
            w = F.softmax(s, dim=-1)[:, 8:]
            ents.append(-(w * torch.log(w.clamp_min(1e-12))).sum(-1).mean().item())
            maxw.append(w.max(-1).values.mean().item())
            smax.append(s[torch.isfinite(s)].abs().max().item())
        stats[f"attn_entropy_L{i}"] = sum(ents) / len(ents)
        stats[f"attn_maxw_L{i}"] = sum(maxw) / len(maxw)
        stats[f"score_absmax_L{i}"] = max(smax)
        x = blk(x)
    stats["resid_std_final"] = x.std().item()
    model.train()
    return stats


def train(args):
    torch.set_num_threads(1)
    text = (ROOT / "data" / "neko.txt").read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(len(data) * 0.9)
    train_data, val_data = data[:n], data[n:]

    torch.manual_seed(args.seed)
    model = GPT(vocab_size=len(chars), n_layer=args.layers, **CFG)
    ln_on = args.ln == "on"
    if not ln_on:
        for blk in model.blocks:
            blk.ln1, blk.ln2 = nn.Identity(), nn.Identity()
        model.ln_f = nn.Identity()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    gen = torch.Generator().manual_seed(args.seed)
    probe_x, _ = get_batch(val_data, CFG["block_size"], 8, torch.Generator().manual_seed(3))

    tag = f"ln{args.ln}_L{args.layers}_lr{args.lr:g}_s{args.seed}"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "iters").mkdir(exist_ok=True)
    eval_rows, iter_rows = [], []
    t0 = time.time()
    status = "ok"
    for it in range(args.iters + 1):
        if it % EVAL_EVERY == 0:
            tr = eval_loss(model, train_data, CFG["block_size"], torch.Generator().manual_seed(2))
            va = eval_loss(model, val_data, CFG["block_size"], torch.Generator().manual_seed(2))
            row = {"iter": it, "train_loss": tr, "val_loss": va, **probe(model, probe_x, ln_on),
                   "elapsed_sec": time.time() - t0}
            eval_rows.append(row)
            print(f"[{tag}] iter {it:5d} train {tr:.4f} val {va:.4f}", flush=True)
            if not (math.isfinite(tr) and math.isfinite(va)):
                status = f"non-finite eval at iter {it}"
                break
        if it == args.iters:
            break
        x, y = get_batch(train_data, CFG["block_size"], BATCH, gen)
        opt.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), y.view(-1))
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")).item()
        iter_rows.append((it, loss.item(), gnorm))
        if not math.isfinite(loss.item()):
            status = f"non-finite loss at iter {it}"
            break
        opt.step()

    keys = list(eval_rows[0].keys())
    with open(OUT / f"train_{tag}.csv", "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in eval_rows:
            f.write(",".join(f"{r[k]:.6g}" for k in keys) + "\n")
    with open(OUT / "iters" / f"iters_{tag}.csv", "w", encoding="utf-8") as f:
        f.write("iter,batch_loss,grad_norm\n")
        for it, l, g in iter_rows:
            f.write(f"{it},{l:.6g},{g:.6g}\n")
    total = time.time() - t0
    (OUT / f"meta_{tag}.json").write_text(json.dumps(
        {"status": status, "iters_done": iter_rows[-1][0] + 1 if iter_rows else 0,
         "total_sec": round(total, 1), "ln": args.ln, "layers": args.layers, "lr": args.lr,
         "seed": args.seed, "batch": BATCH, **CFG}, indent=1))
    print(f"[{tag}] {status}, {total:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["cheap", "train"])
    ap.add_argument("--ln", choices=["on", "off"], default="on")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--iters", type=int, default=2000)
    args = ap.parse_args()
    # torch.set_num_threads does not cap the BLAS that torch calls; this does
    with threadpool_limits(limits=1):
        cheap() if args.part == "cheap" else train(args)


if __name__ == "__main__":
    main()
