# Exports precomputed activations of the trained checkpoint (ckpt_best.npz)
# for the interactive model explorer (explorer/index.html).
#
# For each preset sentence it runs the forward pass of gpt.GPT layer by layer
# and dumps every stage (embeddings, per-head q/k/v/attention, residuals,
# FFN, final logits top-k) as rounded floats.
#
# Usage: python export_explorer_data.py   -> writes ../../explorer/data_neko.js

from pathlib import Path
import json

import numpy as np

import gpt
from inspect_attention import load_model

ROOT = Path(__file__).resolve().parents[2]

PRESETS = [
    # verbatim corpus lines only (never fabricate)
    "吾輩は猫である。名前はまだ無い。",
    "「どっちの方角へ足が向くかね」と主人は真面目な顔をして、",
]


def r(t, nd=3):
    """Array -> nested lists rounded to nd decimals."""
    return [[round(float(v), nd) for v in row] for row in t]


def trace(model, chars, stoi, text):
    idx = np.array([[stoi[c] for c in text]])
    T = idx.shape[1]
    te = model.tok_emb.forward(idx)[0]
    pe = model.pos_emb.forward(np.arange(T))
    x = (te + pe)[None]

    blocks = []
    for block in model.blocks:
        h_in = block.ln1.forward(x)
        sa_out = block.sa.forward(h_in)      # each Head keeps its q, k, v and weights w
        heads = [{"q": r(h.q[0]), "k": r(h.k[0]), "v": r(h.v[0]),
                  "attn": r(h.w[0], 4), "out": r((h.w @ h.v)[0])}
                 for h in block.sa.heads]
        res1 = x + sa_out
        ln2 = block.ln2.forward(res1)
        ffn_out = block.ff.forward(ln2)
        res2 = res1 + ffn_out
        blocks.append({
            "ln1": r(h_in[0]), "heads": heads, "sa_out": r(sa_out[0]),
            "res1": r(res1[0]), "ln2": r(ln2[0]), "ffn_out": r(ffn_out[0]),
            "res2": r(res2[0]),
        })
        x = res2

    ln_f = model.ln_f.forward(x)
    probs = gpt.softmax(model.head.forward(ln_f)[0])   # (T, V)
    topi = np.argsort(probs, axis=-1)[:, ::-1][:, :8]
    top = [[{"ch": chars[i], "p": round(float(probs[t, i]), 4)} for i in topi[t]]
           for t in range(T)]

    return {
        "text": text,
        "tokens": list(text),
        "ids": idx[0].tolist(),
        "tok_emb": r(te), "pos_emb": r(pe), "x0": r((te + pe)),
        "blocks": blocks,
        "ln_f": r(ln_f[0]),
        "top": top,
    }


def main():
    model, chars, stoi = load_model()
    n_embd, n_head = model.tok_emb.W.shape[1], len(model.blocks[0].sa.heads)
    cfg = {"n_embd": n_embd, "n_head": n_head, "n_layer": len(model.blocks),
           "head_size": n_embd // n_head, "vocab_size": len(chars)}
    data = {"cfg": cfg, "presets": [trace(model, chars, stoi, t) for t in PRESETS]}

    corpus = (ROOT / "data" / "neko.txt").read_text(encoding="utf-8")
    for p in PRESETS:
        if p not in corpus:
            raise ValueError(f"preset not verbatim in corpus: {p}")

    out = ROOT / "explorer" / "data_neko.js"
    out.parent.mkdir(exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    out.write_text("window.EXPLORER_DATA = " + payload + ";\n", encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
