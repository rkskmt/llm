# Measured facts for scaling-appendix.qmd: train the SAME GPT recipe on the
# SAME data for the SAME number of steps, varying only model width (n_embd).
# Every number the appendix quotes comes from this script's output.
#
# Protocol: neko.txt, train/val = first 90% / last 10% (same as train_neko.py),
# batch 32, block 64, AdamW lr 1e-3, seed 42, 2,000 iters, NumPy GPT (gpt.py),
# BLAS limited to one thread.
# Artifacts -> data/runs/scaling/ (CSV, samples, and run metadata).  One width
# per call writes scaling_d<width>.json; --merge collects them into the CSVs.
#
# Usage: python experiments_scaling.py --width 96
#        python experiments_scaling.py --merge

import argparse
import json
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import gpt
from train_neko import eval_loss, get_batch, load_corpus, sample

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "data" / "runs" / "scaling"

WIDTHS = [12, 24, 48, 96, 192]   # n_embd; n_head=4, n_layer=2, block=64 fixed
ITERS = 2000
BATCH = 32
LR = 1e-3


def run_width(width, iters):
    chars, train_data, val_data = load_corpus()
    np.random.seed(42)
    cfg = dict(n_embd=width, n_head=4, n_layer=2, block_size=64)
    model = gpt.GPT(vocab_size=len(chars), **cfg)
    n_params = sum(p.size for p, _ in model.params())
    opt = gpt.AdamW(model.params(), lr=LR)
    batch_rng = np.random.default_rng(1)

    t0 = time.time()
    best_val, curve = float("inf"), []
    for it in range(1, iters + 1):
        x, y = get_batch(train_data, cfg["block_size"], BATCH, batch_rng)
        _, dlogits = gpt.cross_entropy(model.forward(x), y)
        model.backward(dlogits)
        opt.step()
        if it % 500 == 0:
            va = eval_loss(model, val_data, cfg["block_size"])
            best_val = min(best_val, va)
            curve.append((it, round(va, 4)))
            print(f"d={width:3d} iter {it:5d} | val {va:.4f}", flush=True)
    total = time.time() - t0
    tr = eval_loss(model, train_data, cfg["block_size"])
    va = eval_loss(model, val_data, cfg["block_size"])
    out = {"n_embd": width, "params": n_params, "train_loss": round(tr, 4),
           "val_loss": round(va, 4), "best_val_loss": round(best_val, 4),
           "ms_per_iter": round(total / iters * 1000), "total_sec": round(total, 1),
           "curve": curve,
           "sample": sample(model, chars, n_chars=80, seed=0, temperature=0.8,
                            top_k=40, prompt="吾輩は")}
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / f"scaling_d{width}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"d={width:3d} params {n_params:8,d} | train {tr:.4f} | val {va:.4f}", flush=True)


def merge(iters):
    runs = [json.loads((RUN / f"scaling_d{w}.json").read_text()) for w in WIDTHS]
    with open(RUN / "scaling.csv", "w", encoding="utf-8") as f:
        f.write("n_embd,params,train_loss,val_loss,best_val_loss,ms_per_iter,total_sec\n")
        for r in runs:
            f.write(",".join(str(r[k]) for k in ["n_embd", "params", "train_loss", "val_loss",
                                                 "best_val_loss", "ms_per_iter", "total_sec"]) + "\n")
    with open(RUN / "scaling_curve.csv", "w", encoding="utf-8") as f:
        f.write("n_embd,iter,val_loss\n")
        for r in runs:
            for it, va in r["curve"]:
                f.write(f"{r['n_embd']},{it},{va}\n")
    with open(RUN / "scaling_samples.txt", "w", encoding="utf-8") as f:
        f.write("\n\n".join(f"===== n_embd {r['n_embd']} ({r['params']:,} params) =====\n吾輩は{r['sample']}"
                            for r in runs) + "\n")
    (RUN / "scaling_meta.json").write_text(json.dumps(
        {"implementation": "gpt.py (NumPy)", "blas_threads": 1, "iters": iters,
         "widths": WIDTHS, "batch": BATCH, "lr": LR, "seed": 42}, indent=2) + "\n")
    print(f"artifacts -> {RUN}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--iters", type=int, default=ITERS)
    args = ap.parse_args()
    with threadpool_limits(limits=1):
        merge(args.iters) if args.merge else run_width(args.width, args.iters)


if __name__ == "__main__":
    main()
