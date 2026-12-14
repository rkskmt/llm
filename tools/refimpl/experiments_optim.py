# Plain gradient descent vs AdamW for the three models of the first half
# (bigram-neural, embeddings, mlp-lm), in NumPy with gpt.py's layers, to decide
# which optimizer those decks can teach and what each one shows.
#
#   python experiments_optim.py bigram
#       one-hot x W (75x75, zero init), full batch, 2000 steps; GD at several
#       learning rates and AdamW lr 0.5.  Loss, and how far the learned table
#       is from the counted one, overall and for frequent vs rare rows.
#   python experiments_optim.py emb --opt gd|adamw --lr LR --seed S
#       Embedding(V, 2) + Linear(2, V) on neko.txt, batch 1024, 3000 steps.
#       Loss on fixed batches, and the two observations the deck makes about
#       the 2-d map: how far 吾 sits from the rest, how close the kanji
#       numerals sit to each other.
#   python experiments_optim.py mlp --opt gd|adamw --lr LR --seed S
#       Embedding(75, 8) + Linear(24, 64) + ReLU + Linear(64, 75), ctx 3,
#       batch 256, 10000 steps; train / val loss of the place-name model.
#
# Outputs: data/runs/optim/*.json

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from gpt import AdamW, Embedding, Linear, ReLU, cross_entropy, softmax

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "runs" / "optim"


class GD:
    def __init__(self, params, lr):
        self.params, self.lr = params, lr

    def step(self):
        for p, g in self.params:
            p -= self.lr * g


def make_opt(name, params, lr):
    return GD(params, lr) if name == "gd" else AdamW(params, lr=lr)


def chimei():
    lines = (ROOT / "data" / "chimei.csv").read_text(encoding="utf-8").splitlines()[1:]
    names = [l.split(",")[0] for l in lines]
    chars = ["・"] + sorted(set("".join(names)))
    return names, chars, {c: i for i, c in enumerate(chars)}


# ------------------------------------------------------------------ bigram

def bigram():
    names, chars, stoi = chimei()
    xs, ys = [], []
    for name in names:
        seq = "・" + name + "・"
        for a, b in zip(seq, seq[1:]):
            xs.append(stoi[a])
            ys.append(stoi[b])
    xs, ys = np.array(xs), np.array(ys)
    V = len(chars)
    X = np.eye(V)[xs]
    N = np.zeros((V, V))
    np.add.at(N, (xs, ys), 1)
    P_count = N / N.sum(axis=1, keepdims=True)
    count_loss = -np.log(P_count[xs, ys]).mean()
    row_n = N.sum(axis=1)
    frequent, rare = row_n >= 100, row_n < 100

    res = {"pairs": len(xs), "count_table_loss": count_loss,
           "rows_frequent": int(frequent.sum()), "rows_rare": int(rare.sum()), "arms": {}}
    log_at = [1, 10, 50, 100, 200, 500, 1000, 2000]
    for opt_name, lr in [("gd", 1), ("gd", 10), ("gd", 50), ("gd", 100), ("gd", 300),
                         ("gd", 1000), ("adamw", 0.5)]:
        W = np.zeros((V, V))
        dW = np.zeros_like(W)
        opt = make_opt(opt_name, [(W, dW)], lr)
        rows = []
        for it in range(1, 2001):
            loss, dlogits = cross_entropy(X @ W, ys)
            dW[...] = X.T @ dlogits
            opt.step()
            if it in log_at:
                d = np.abs(softmax(W) - P_count)
                rows.append({"step": it, "loss_before_step": round(float(loss), 4),
                             "max_dP": round(float(d.max()), 4), "mean_dP": round(float(d.mean()), 5),
                             "max_dP_frequent_rows": round(float(d[frequent].max()), 4),
                             "max_dP_rare_rows": round(float(d[rare].max()), 4)})
        res["arms"][f"{opt_name}_lr{lr:g}"] = rows
        print(opt_name, lr, rows[-1], flush=True)
    return res


# ------------------------------------------------------------------ embeddings

def emb(opt_name, lr, seed, steps=3000):
    text = (ROOT / "data" / "neko.txt").read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    V = len(chars)
    data = np.array([stoi[c] for c in text])
    xs, ys = data[:-1], data[1:]
    counts = np.bincount(data, minlength=V)
    frequent = np.where(counts >= 50)[0]
    numerals = [stoi[c] for c in "一二三四五六七八九十" if c in stoi]

    np.random.seed(seed)
    E, L = Embedding(V, 2), Linear(2, V)
    opt = make_opt(opt_name, E.params() + L.params(), lr)
    rng = np.random.default_rng(seed)
    eval_rng = np.random.default_rng(100)
    eval_ix = [eval_rng.integers(0, len(xs), 4096) for _ in range(10)]

    def eval_loss():
        return float(np.mean([cross_entropy(L.forward(E.forward(xs[ix])), ys[ix])[0] for ix in eval_ix]))

    def map_stats():
        P = E.W[frequent]
        center = np.median(P, axis=0)
        spread = np.median(np.linalg.norm(P - center, axis=1))
        wa = np.linalg.norm(E.W[stoi["吾"]] - center) / spread
        pd = np.linalg.norm(P[:, None] - P[None], axis=-1)
        typical = np.median(pd[np.triu_indices(len(P), 1)])
        nm = E.W[numerals]
        npd = np.linalg.norm(nm[:, None] - nm[None], axis=-1)[np.triu_indices(len(nm), 1)]
        return {"wa_distance_over_spread": round(float(wa), 2),
                "numerals_median_pair_dist_over_typical": round(float(np.median(npd) / typical), 3)}

    rows = []
    for it in range(1, steps + 1):
        ix = rng.integers(0, len(xs), 1024)
        loss, dlogits = cross_entropy(L.forward(E.forward(xs[ix])), ys[ix])
        E.backward(L.backward(dlogits))
        opt.step()
        if it in (1, 100, 300, 1000, 2000, 3000):
            rows.append({"step": it, "batch_loss": round(float(loss), 4),
                         "eval_loss": round(eval_loss(), 4), **map_stats()})
            print(opt_name, lr, seed, rows[-1], flush=True)
    return {"opt": opt_name, "lr": lr, "seed": seed, "rows": rows}


# ------------------------------------------------------------------ mlp

def mlp(opt_name, lr, seed, steps=10000, ctx=3):
    names, chars, stoi = chimei()
    perm = np.random.default_rng(42).permutation(len(names))
    n = int(len(names) * 0.9)
    train = [names[i] for i in perm[:n]]
    val = [names[i] for i in perm[n:]]

    def windows(ns):
        xs, ys = [], []
        for name in ns:
            seq = [0] * ctx + [stoi[c] for c in name] + [0]
            for i in range(len(seq) - ctx):
                xs.append(seq[i:i + ctx])
                ys.append(seq[i + ctx])
        return np.array(xs), np.array(ys)

    X, y = windows(train)
    Xv, yv = windows(val)
    np.random.seed(seed)
    E, L1, act, L2 = Embedding(75, 8), Linear(8 * ctx, 64), ReLU(), Linear(64, 75)
    opt = make_opt(opt_name, E.params() + L1.params() + L2.params(), lr)
    rng = np.random.default_rng(seed)

    def forward(xb):
        e = E.forward(xb)
        return L2.forward(act.forward(L1.forward(e.reshape(len(xb), -1))))

    rows = []
    for it in range(1, steps + 1):
        ix = rng.integers(0, len(X), 256)
        loss, dlogits = cross_entropy(forward(X[ix]), y[ix])
        dh = L1.backward(act.backward(L2.backward(dlogits)))
        E.backward(dh.reshape(len(ix), ctx, 8))
        opt.step()
        if it in (1, 300, 1000, 3000, 10000):
            rows.append({"step": it,
                         "train_loss": round(float(cross_entropy(forward(X), y)[0]), 4),
                         "val_loss": round(float(cross_entropy(forward(Xv), yv)[0]), 4)})
            print(opt_name, lr, seed, rows[-1], flush=True)
    return {"opt": opt_name, "lr": lr, "seed": seed, "train_pairs": len(X), "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["bigram", "emb", "mlp"])
    ap.add_argument("--opt", choices=["gd", "adamw"], default="gd")
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        if args.part == "bigram":
            res, name = bigram(), "bigram.json"
        elif args.part == "emb":
            res, name = emb(args.opt, args.lr, args.seed), f"emb_{args.opt}_lr{args.lr:g}_s{args.seed}.json"
        else:
            res, name = mlp(args.opt, args.lr, args.seed), f"mlp_{args.opt}_lr{args.lr:g}_s{args.seed}.json"
    (OUT / name).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
