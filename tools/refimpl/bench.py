# Compares the NumPy GPT (gpt.py, float64) with the PyTorch GPT (gpt_torch.py,
# float32) at the deck
# config (n_embd 96, 4 heads, 2 blocks, block 64, batch 32, vocab of neko.txt).
#
#   python bench_np.py speed
#       ms per training iteration (batch, forward, loss, backward, AdamW step)
#       for torch with 1 thread, numpy with 1 BLAS thread, and numpy with the
#       BLAS default thread count; numpy also split into forward / backward /
#       step.  5 warm-up iterations, then ITERS_TIMED timed ones.
#   python bench_np.py curve [--iters 1000]
#       trains both from the same initial weights on the same batches (1 thread
#       each) and logs train/val loss every 100 iterations on the same eval
#       batches, to show that the NumPy version learns like the PyTorch one.
#
# Outputs: data/runs/numpy/{speed.json, curve.csv}

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_info, threadpool_limits

import gpt
from check_grad import copy_to_torch
from gpt_torch import GPT as TorchGPT

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "runs" / "numpy"
CFG = dict(n_embd=96, n_head=4, n_layer=2, block_size=64)
BATCH = 32
ITERS_TIMED = 50


def load_data():
    text = (ROOT / "data" / "neko.txt").read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text], dtype=np.int64)
    n = int(len(data) * 0.9)
    return chars, data[:n], data[n:]


def get_batch(data, rng, batch=BATCH, T=CFG["block_size"]):
    ix = rng.integers(0, len(data) - T - 1, batch)
    x = np.stack([data[i:i + T] for i in ix])
    y = np.stack([data[i + 1:i + T + 1] for i in ix])
    return x, y


def np_iter(model, opt, x, y, split=None):
    t0 = time.perf_counter()
    logits = model.forward(x)
    loss, dlogits = gpt.cross_entropy(logits, y)
    t1 = time.perf_counter()
    model.backward(dlogits)
    t2 = time.perf_counter()
    opt.step()
    t3 = time.perf_counter()
    if split is not None:
        split.append((t1 - t0, t2 - t1, t3 - t2))
    return loss


def torch_iter(model, opt, x, y):
    opt.zero_grad()
    logits = model(torch.from_numpy(x))
    loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), torch.from_numpy(y).view(-1))
    loss.backward()
    opt.step()
    return loss.item()


def timed(fn, batches):
    for x, y in batches[:5]:
        fn(x, y)
    ts = []
    for x, y in batches[5:]:
        t0 = time.perf_counter()
        fn(x, y)
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts) * 1000
    return {"mean_ms": round(float(ts.mean()), 1), "median_ms": round(float(np.median(ts)), 1),
            "min_ms": round(float(ts.min()), 1), "max_ms": round(float(ts.max()), 1)}


def speed():
    chars, train, _ = load_data()
    rng = np.random.default_rng(0)
    batches = [get_batch(train, rng) for _ in range(5 + ITERS_TIMED)]
    res = {"blas": [(i["internal_api"], i["filepath"].split("/")[-1], i["num_threads"])
                    for i in threadpool_info()],
           "cfg": {**CFG, "batch": BATCH, "vocab": len(chars)}, "iters_timed": ITERS_TIMED}

    # torch here uses the system OpenBLAS, which ignores torch.set_num_threads;
    # threadpool_limits caps every BLAS loaded in the process, torch's included
    torch.set_num_threads(1)
    m_t = TorchGPT(vocab_size=len(chars), **CFG)
    o_t = torch.optim.AdamW(m_t.parameters(), lr=1e-3)
    with threadpool_limits(limits=1):
        res["blas_during_1thread"] = [(i["internal_api"], i["filepath"].split("/")[-1], i["num_threads"])
                                      for i in threadpool_info()]
        res["torch_1thread"] = timed(lambda x, y: torch_iter(m_t, o_t, x, y), batches)

    for label, limit in [("numpy_1thread", 1), ("numpy_default_threads", None)]:
        np.random.seed(0)
        m = gpt.GPT(vocab_size=len(chars), **CFG)
        o = gpt.AdamW(m.params(), lr=1e-3)
        split = []
        if limit is None:
            res[label] = timed(lambda x, y: np_iter(m, o, x, y, split), batches)
        else:
            with threadpool_limits(limits=limit):
                res[label] = timed(lambda x, y: np_iter(m, o, x, y, split), batches)
        s = np.array(split[5:]) * 1000
        res[label]["split_mean_ms"] = {"forward_and_loss": round(float(s[:, 0].mean()), 1),
                                       "backward": round(float(s[:, 1].mean()), 1),
                                       "adamw_step": round(float(s[:, 2].mean()), 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "speed.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def curve(iters):
    torch.set_num_threads(1)
    chars, train, val = load_data()
    V = len(chars)
    np.random.seed(0)
    m_np = gpt.GPT(vocab_size=V, **CFG)
    m_t = TorchGPT(vocab_size=V, **CFG)
    copy_to_torch(m_np, m_t, CFG["n_layer"], CFG["n_head"])
    o_np = gpt.AdamW(m_np.params(), lr=1e-3)
    o_t = torch.optim.AdamW(m_t.parameters(), lr=1e-3)
    rng = np.random.default_rng(1)
    eval_sets = {name: [get_batch(d, np.random.default_rng(2 + j)) for j in range(10)]
                 for name, d in [("train", train), ("val", val)]}

    def eval_np():
        return {k: float(np.mean([gpt.cross_entropy(m_np.forward(x), y)[0] for x, y in b]))
                for k, b in eval_sets.items()}

    @torch.no_grad()
    def eval_t():
        out = {}
        for k, b in eval_sets.items():
            ls = [F.cross_entropy(m_t(torch.from_numpy(x)).view(-1, V), torch.from_numpy(y).view(-1)).item()
                  for x, y in b]
            out[k] = float(np.mean(ls))
        return out

    rows = []
    t0 = time.time()
    with threadpool_limits(limits=1):
        for it in range(iters + 1):
            if it % 100 == 0:
                e_np, e_t = eval_np(), eval_t()
                rows.append((it, e_np["train"], e_np["val"], e_t["train"], e_t["val"], time.time() - t0))
                print(f"iter {it:5d} numpy train {e_np['train']:.4f} val {e_np['val']:.4f} | "
                      f"torch train {e_t['train']:.4f} val {e_t['val']:.4f}", flush=True)
            if it == iters:
                break
            x, y = get_batch(train, rng)
            np_iter(m_np, o_np, x, y)
            torch_iter(m_t, o_t, x, y)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "curve.csv", "w", encoding="utf-8") as f:
        f.write("iter,numpy_train,numpy_val,torch_train,torch_val,elapsed_sec\n")
        for r in rows:
            f.write(",".join(f"{v:.6g}" for v in r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["speed", "curve"])
    ap.add_argument("--iters", type=int, default=1000)
    args = ap.parse_args()
    speed() if args.part == "speed" else curve(args.iters)


if __name__ == "__main__":
    main()
