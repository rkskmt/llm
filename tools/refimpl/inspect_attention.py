# Inspects the attention patterns of the trained checkpoint (ckpt_best.npz).
# Run before writing any deck text that describes what the trained heads look
# at: every claim about head behaviour must come from this script's output.
#
# Usage: python inspect_attention.py [--out DIR]
#   Prints per-head statistics and dumps labelled heatmaps (PNG) to DIR.

import argparse
from pathlib import Path

import japanize_matplotlib  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np

import gpt

ROOT = Path(__file__).resolve().parents[2]


def load_model():
    model, chars, _ = gpt.load(ROOT / "data" / "runs" / "neko" / "ckpt_best.npz")
    stoi = {c: i for i, c in enumerate(chars)}
    return model, chars, stoi


def attention_maps(model, idx):
    """Each head's attention weights for the first sequence of idx.

    Returns maps[layer][head] = (T, T) array: the weights each Head kept
    from the forward pass (gpt.Head.forward stores them as .w).
    """
    model.forward(idx)
    return [[head.w[0] for head in block.sa.heads] for block in model.blocks]


def head_stats(w):
    """Summary numbers for one head's (T, T) attention map."""
    T = w.shape[0]
    rows = np.arange(T)
    self_mass = w[rows, rows].mean()
    prev_mass = w[rows[1:], rows[1:] - 1].mean()
    first_mass = w[:, 0].mean()
    # expected backward offset per query, averaged (skip t=0, trivially 0)
    offsets = [(w[t, :t + 1] * (t - np.arange(t + 1))).sum() for t in range(1, T)]
    mean_offset = sum(offsets) / len(offsets)
    ent = -(np.log(np.maximum(w, 1e-12)) * w).sum(axis=-1)[1:].mean()
    max_ent = np.log(np.arange(2, T + 1)).mean()
    return self_mass, prev_mass, first_mass, mean_offset, ent, max_ent


def report(model, chars, stoi, text, tag, outdir, focus=()):
    idx = np.array([[stoi[c] for c in text]])
    maps = attention_maps(model, idx)
    T = len(text)
    print(f"\n== probe [{tag}] ({T} chars): {text}")
    print("layer head | self   prev   first  mean_bk_offset  entropy(/max)")
    for li, layer in enumerate(maps):
        for hi, w in enumerate(layer):
            s, p, f0, off, ent, ment = head_stats(w)
            print(f"  L{li} H{hi}   | {s:.3f}  {p:.3f}  {f0:.3f}  "
                  f"{off:14.2f}  {ent:.2f}/{ment:.2f}")

    # top attended positions from the last char, a mid char, and any extras
    for t in dict.fromkeys([T - 1, T // 2, *focus]):
        print(f"  query at position {t} ('{text[t]}') — top-3 per head:")
        for li, layer in enumerate(maps):
            for hi, w in enumerate(layer):
                top = np.argsort(w[t])[::-1][:3]
                cells = [f"'{text[j]}'@{j}:{w[t, j]:.2f}" for j in top]
                print(f"    L{li} H{hi}: " + "  ".join(cells))

    # labelled heatmap grid (readable up to ~30 chars)
    n_layer, n_head = len(maps), len(maps[0])
    fig, axes = plt.subplots(n_layer, n_head,
                             figsize=(4.2 * n_head, 4.4 * n_layer))
    for li in range(n_layer):
        for hi in range(n_head):
            ax = axes[li][hi]
            ax.imshow(maps[li][hi], cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(T)); ax.set_yticks(range(T))
            ax.set_xticklabels(list(text), fontsize=6)
            ax.set_yticklabels(list(text), fontsize=6)
            ax.set_title(f"layer {li} head {hi}", fontsize=10)
    fig.suptitle(f"attention maps — {tag}", fontsize=12)
    plt.tight_layout()
    path = outdir / f"attn_{tag}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"  heatmaps -> {path}")


def bertviz_html(model, stoi, text, path):
    """Interactive head view of the real maps (bertviz, html_action='return').

    Note: the generated HTML loads d3/jquery/require.js from cdnjs — viewing
    it needs internet access.
    """
    import torch                 # bertviz takes torch tensors; only this build step needs torch
    from bertviz import head_view

    idx = np.array([[stoi[c] for c in text]])
    maps = attention_maps(model, idx)
    # bertviz expects one (B, n_head, T, T) tensor per layer
    attn = [torch.from_numpy(np.stack(layer)[None]) for layer in maps]
    html = head_view(attn, list(text), html_action="return")
    path.write_text("<html><head><meta charset='utf-8'></head><body>"
                    + html.data + "</body></html>", encoding="utf-8")
    print(f"  bertviz -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="attention_maps")
    args = ap.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    model, chars, stoi = load_model()

    probes = {
        # opening line (verbatim; focus 12 = 「だ」 right before 「無」)
        "opening": ("吾輩は猫である。名前はまだ無い。", (12,)),
        # dialogue with quote brackets (verbatim in the corpus)
        "dialogue": ("「どっちの方角へ足が向くかね」と主人は真面目な顔をして、", ()),
    }
    text = (ROOT / "data" / "neko.txt").read_text(encoding="utf-8")
    for tag, (probe, focus) in probes.items():
        if probe not in text:
            raise ValueError(f"probe [{tag}] is not verbatim in the corpus")
        report(model, chars, stoi, probe, tag, outdir, focus)
        bertviz_html(model, stoi, probe, outdir / f"bertviz_{tag}.html")


if __name__ == "__main__":
    main()
