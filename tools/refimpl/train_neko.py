# Canonical training run on data/neko.txt with the NumPy GPT (gpt.py).
# Produces the artifacts the decks read (data/runs/neko/): loss log, snapshot
# samples during training, the final checkpoint (ckpt_<tag>.npz), and the
# checkpoint at the lowest val loss among the evaluations (ckpt_best.npz).
#
# BLAS is limited to one thread: for a model this small more threads are not
# faster and their timing varies (course-arc.md, measured log), and one thread
# behaves the same on every student machine.
#
# --rise R stops the run once the val loss has risen R above its minimum (so the
# loss curve shows overfitting without a fixed, guessed length); --iters caps it.
#
# Usage: python train_neko.py [--iters N] [--rise R] [--tag NAME]

import argparse
import json
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import gpt

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "data" / "runs" / "neko"

# model config quoted throughout the decks — change only together with course-arc.md
CFG = dict(n_embd=96, n_head=4, n_layer=2, block_size=64)
BATCH = 32
LR = 1e-3
EVAL_EVERY = 500
SNAPSHOT_AT = [0, 50, 200, 500, 1000, 2000, 5000, 10000]


def load_corpus():
    text = (ROOT / "data" / "neko.txt").read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text])
    n = int(len(data) * 0.9)
    return chars, data[:n], data[n:]


def get_batch(data, block_size, batch_size, rng):
    ix = rng.integers(0, len(data) - block_size - 1, batch_size)
    x = np.stack([data[i:i + block_size] for i in ix])
    y = np.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x, y


def eval_loss(model, data, block_size, seed=2, n_batches=10):
    rng = np.random.default_rng(seed)
    losses = [gpt.cross_entropy(model.forward(x), y)[0]
              for x, y in (get_batch(data, block_size, 32, rng) for _ in range(n_batches))]
    return float(np.mean(losses))


def sample(model, chars, n_chars=150, seed=0, temperature=1.0, top_k=None, prompt="\n"):
    np.random.seed(seed)
    stoi = {c: i for i, c in enumerate(chars)}
    idx = np.array([[stoi[c] for c in prompt]])
    out = model.generate(idx, n_chars, temperature=temperature, top_k=top_k)
    return "".join(chars[i] for i in out[0])[len(prompt):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=5000)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--rise", type=float, default=None)
    args = ap.parse_args()

    chars, train_data, val_data = load_corpus()
    print(f"vocab {len(chars)}, train {len(train_data)}, val {len(val_data)}")

    np.random.seed(42)
    model = gpt.GPT(vocab_size=len(chars), **CFG)
    n_params = sum(p.size for p, _ in model.params())
    print(f"params: {n_params:,}")
    opt = gpt.AdamW(model.params(), lr=LR)

    RUN.mkdir(parents=True, exist_ok=True)
    log_rows, snaps = [], []
    batch_rng = np.random.default_rng(1)

    t0 = time.time()
    best_val = float("inf")
    for it in range(args.iters + 1):
        if it in SNAPSHOT_AT:
            snaps.append((it, sample(model, chars, n_chars=120, seed=7)))
        if it % EVAL_EVERY == 0:
            tr = eval_loss(model, train_data, CFG["block_size"])
            va = eval_loss(model, val_data, CFG["block_size"])
            el = time.time() - t0
            log_rows.append((it, round(tr, 4), round(va, 4), round(el, 1)))
            print(f"iter {it:6d} | train {tr:.4f} | val {va:.4f} | {el:7.1f}s", flush=True)
            if va < best_val:                     # early stopping: keep the lowest-val weights
                best_val = va
                gpt.save(RUN / "ckpt_best.npz", model, chars, CFG)
                (RUN / "meta_best.json").write_text(json.dumps(
                    {"iters": it, "val_loss": round(va, 4), "from_run": args.tag,
                     "batch": BATCH, "lr": LR, **CFG}, indent=1))
            if args.rise is not None and va - best_val >= args.rise:
                print(f"val is {va - best_val:.4f} above its minimum: stop", flush=True)
                break
        if it == args.iters:
            break
        x, y = get_batch(train_data, CFG["block_size"], BATCH, batch_rng)
        loss, dlogits = gpt.cross_entropy(model.forward(x), y)
        model.backward(dlogits)
        opt.step()

    total = time.time() - t0
    args.iters = it
    print(f"total: {total:.1f}s for {args.iters} iters ({total / max(args.iters, 1) * 1000:.0f} ms/iter)")

    tag = args.tag
    with open(RUN / f"loss_{tag}.csv", "w", encoding="utf-8") as f:
        f.write("iter,train_loss,val_loss,elapsed_sec\n")
        for r in log_rows:
            f.write(",".join(map(str, r)) + "\n")
    with open(RUN / f"snapshots_{tag}.txt", "w", encoding="utf-8") as f:
        for it, s in snaps:
            f.write(f"===== iter {it} =====\n{s}\n\n")
    gpt.save(RUN / f"ckpt_{tag}.npz", model, chars, CFG)
    (RUN / f"meta_{tag}.json").write_text(json.dumps(
        {"iters": args.iters, "params": n_params, "total_sec": round(total, 1),
         "blas_threads": 1, "batch": BATCH, "lr": LR, **CFG}, indent=1))
    print(f"artifacts -> {RUN}")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
