# Verifies every backward pass in gpt_np.py.
#   1. Finite differences: a tiny GPT in float64; every parameter, a few random
#      entries each; relative error between the analytic and numerical gradient.
#   2. PyTorch: the deck-size GPT in float32 with gpt_np's weights copied into
#      gpt.GPT; logits, loss, every parameter gradient, and the parameters after
#      one AdamW step must agree.
# Run after changing gpt_np.py.

import numpy as np
import torch
import torch.nn.functional as F

import gpt_np
from gpt import GPT as TorchGPT


def finite_difference_check():
    gpt_np.DTYPE = np.float64
    rng = np.random.default_rng(0)
    model = gpt_np.GPT(vocab_size=11, n_embd=8, n_head=2, n_layer=2, block_size=6, seed=1)
    idx = rng.integers(0, 11, (3, 6))
    tgt = rng.integers(0, 11, (3, 6))

    def loss_only():
        return gpt_np.cross_entropy(model.forward(idx), tgt)[0]

    model.zero_grad()
    _, dlogits = gpt_np.cross_entropy(model.forward(idx), tgt)
    model.backward(dlogits)

    worst = 0.0
    h = 1e-6
    for n, p in enumerate(model.parameters()):
        flat, gflat = p.value.reshape(-1), p.grad.reshape(-1)
        for i in rng.choice(flat.size, size=min(6, flat.size), replace=False):
            old = flat[i]
            flat[i] = old + h
            lp = loss_only()
            flat[i] = old - h
            lm = loss_only()
            flat[i] = old
            num = (lp - lm) / (2 * h)
            rel = abs(num - gflat[i]) / max(1e-8, abs(num) + abs(gflat[i]))
            worst = max(worst, rel)
    print(f"finite differences: {len(model.parameters())} parameters, worst relative error {worst:.2e}")
    gpt_np.DTYPE = np.float32
    return worst


def copy_to_torch(m_np, m_t):
    sd = {}

    def lin(prefix, lin_np):
        sd[prefix + ".weight"] = lin_np.W.value.T
        if lin_np.b is not None:
            sd[prefix + ".bias"] = lin_np.b.value

    def ln(prefix, ln_np):
        sd[prefix + ".weight"] = ln_np.gamma.value
        sd[prefix + ".bias"] = ln_np.beta.value

    sd["tok_emb.weight"] = m_np.tok_emb.W.value
    sd["pos_emb.weight"] = m_np.pos_emb.W.value
    for i, b in enumerate(m_np.blocks):
        for j, h in enumerate(b.sa.heads):
            for name in ["query", "key", "value"]:
                lin(f"blocks.{i}.sa.heads.{j}.{name}", getattr(h, name))
        lin(f"blocks.{i}.sa.proj", b.sa.proj)
        lin(f"blocks.{i}.ff.net.0", b.ff.l1)
        lin(f"blocks.{i}.ff.net.2", b.ff.l2)
        ln(f"blocks.{i}.ln1", b.ln1)
        ln(f"blocks.{i}.ln2", b.ln2)
    ln("ln_f", m_np.ln_f)
    lin("head", m_np.head)
    own = m_t.state_dict()
    for k, v in sd.items():
        own[k] = torch.from_numpy(np.ascontiguousarray(v))
    m_t.load_state_dict(own)
    # the same order as sd, to pair numpy params with torch params
    return [k for k in sd]


def numpy_param_of(m_np):
    out = [m_np.tok_emb.W, m_np.pos_emb.W]
    for b in m_np.blocks:
        for h in b.sa.heads:
            out += [h.query.W, h.key.W, h.value.W]
        out += [b.sa.proj.W, b.sa.proj.b, b.ff.l1.W, b.ff.l1.b, b.ff.l2.W, b.ff.l2.b,
                b.ln1.gamma, b.ln1.beta, b.ln2.gamma, b.ln2.beta]
    out += [m_np.ln_f.gamma, m_np.ln_f.beta, m_np.head.W, m_np.head.b]
    return out


def torch_check():
    torch.set_num_threads(1)
    cfg = dict(vocab_size=3045, n_embd=96, n_head=4, n_layer=2, block_size=64)
    m_np = gpt_np.GPT(**cfg, seed=0)
    m_t = TorchGPT(**cfg)
    keys = copy_to_torch(m_np, m_t)
    params_np = numpy_param_of(m_np)
    params_t = dict(m_t.named_parameters())

    rng = np.random.default_rng(0)
    idx = rng.integers(0, 3045, (8, 64))
    tgt = rng.integers(0, 3045, (8, 64))

    m_np.zero_grad()
    logits_np = m_np.forward(idx)
    loss_np, dlogits = gpt_np.cross_entropy(logits_np, tgt)
    m_np.backward(dlogits)

    logits_t = m_t(torch.from_numpy(idx))
    loss_t = F.cross_entropy(logits_t.view(-1, 3045), torch.from_numpy(tgt).view(-1))
    loss_t.backward()

    print(f"logits max |diff| {np.abs(logits_np - logits_t.detach().numpy()).max():.2e}, "
          f"loss numpy {loss_np:.6f} torch {loss_t.item():.6f}")
    worst = 0.0
    for k, p in zip(keys, params_np):
        g_t = params_t[k].grad.numpy()
        g_np = p.grad.T if (k.endswith(".weight") and p.grad.ndim == 2
                            and not k.endswith("emb.weight")) else p.grad
        rel = np.abs(g_np - g_t).max() / (np.abs(g_t).max() + 1e-12)
        worst = max(worst, rel)
    print(f"gradients vs torch: {len(keys)} tensors, worst max|diff|/max|grad| {worst:.2e}")

    opt_np = gpt_np.AdamW(m_np.parameters(), lr=1e-3)
    opt_t = torch.optim.AdamW(m_t.parameters(), lr=1e-3)
    opt_np.step()
    opt_t.step()
    worst_p = 0.0
    for k, p in zip(keys, params_np):
        v_t = params_t[k].detach().numpy()
        v_np = p.value.T if (k.endswith(".weight") and p.value.ndim == 2
                             and not k.endswith("emb.weight")) else p.value
        worst_p = max(worst_p, np.abs(v_np - v_t).max())
    print(f"parameters after one AdamW step: max |diff| {worst_p:.2e}")


if __name__ == "__main__":
    finite_difference_check()
    torch_check()
