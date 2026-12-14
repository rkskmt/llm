# Verifies every backward pass in gpt.py (NumPy).
#   1. Finite differences: a tiny GPT; every parameter, a few random entries
#      each; relative error between the analytic and the numerical gradient.
#   2. PyTorch: the deck-size GPT with gpt.py's weights copied into
#      gpt_torch.GPT (in float64); logits, loss, every parameter gradient, and
#      the parameters after one AdamW step must agree.
# Run after changing gpt.py.

import numpy as np
import torch
import torch.nn.functional as F

import gpt
from gpt_torch import GPT as TorchGPT


def torch_names(n_layer, n_head):
    """Names of gpt_torch parameters, in the order of gpt.GPT.params()."""
    names = ["tok_emb.weight", "pos_emb.weight"]
    for i in range(n_layer):
        b = f"blocks.{i}"
        for j in range(n_head):
            names += [f"{b}.sa.heads.{j}.{n}.weight" for n in ["query", "key", "value"]]
        names += [f"{b}.sa.proj.weight", f"{b}.sa.proj.bias",
                  f"{b}.ff.net.0.weight", f"{b}.ff.net.0.bias",
                  f"{b}.ff.net.2.weight", f"{b}.ff.net.2.bias",
                  f"{b}.ln1.weight", f"{b}.ln1.bias", f"{b}.ln2.weight", f"{b}.ln2.bias"]
    return names + ["ln_f.weight", "ln_f.bias", "head.weight", "head.bias"]


def as_torch_layout(name, a):
    """Linear weights are (in, out) in gpt.py and (out, in) in PyTorch."""
    linear_weight = name.endswith(".weight") and a.ndim == 2 and "emb" not in name
    return a.T if linear_weight else a


def copy_to_torch(m_np, m_t, n_layer, n_head):
    names = torch_names(n_layer, n_head)
    own = m_t.state_dict()
    for name, (p, _) in zip(names, m_np.params()):
        own[name] = torch.from_numpy(np.ascontiguousarray(as_torch_layout(name, p))).to(own[name].dtype)
    m_t.load_state_dict(own)
    return names


def finite_difference_check():
    np.random.seed(1)
    model = gpt.GPT(vocab_size=11, n_embd=8, n_head=2, n_layer=2, block_size=6)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 11, (3, 6))
    tgt = rng.integers(0, 11, (3, 6))

    _, dlogits = gpt.cross_entropy(model.forward(idx), tgt)
    model.backward(dlogits)
    grads = [g.copy() for _, g in model.params()]

    worst, h = 0.0, 1e-6
    for (p, _), g in zip(model.params(), grads):
        flat, gflat = p.reshape(-1), g.reshape(-1)
        for i in rng.choice(flat.size, size=min(6, flat.size), replace=False):
            old = flat[i]
            flat[i] = old + h
            lp = gpt.cross_entropy(model.forward(idx), tgt)[0]
            flat[i] = old - h
            lm = gpt.cross_entropy(model.forward(idx), tgt)[0]
            flat[i] = old
            num = (lp - lm) / (2 * h)
            worst = max(worst, abs(num - gflat[i]) / max(1e-8, abs(num) + abs(gflat[i])))
    print(f"finite differences: {len(grads)} parameters, worst relative error {worst:.2e}")


def torch_check():
    torch.set_num_threads(1)
    cfg = dict(vocab_size=3045, n_embd=96, n_head=4, n_layer=2, block_size=64)
    np.random.seed(0)
    m_np = gpt.GPT(**cfg)
    m_t = TorchGPT(**cfg).double()
    names = copy_to_torch(m_np, m_t, cfg["n_layer"], cfg["n_head"])
    tp = dict(m_t.named_parameters())

    rng = np.random.default_rng(0)
    idx = rng.integers(0, 3045, (8, 64))
    tgt = rng.integers(0, 3045, (8, 64))

    logits_np = m_np.forward(idx)
    loss_np, dlogits = gpt.cross_entropy(logits_np, tgt)
    m_np.backward(dlogits)
    logits_t = m_t(torch.from_numpy(idx))
    loss_t = F.cross_entropy(logits_t.view(-1, 3045), torch.from_numpy(tgt).view(-1))
    loss_t.backward()

    print(f"logits max |diff| {np.abs(logits_np - logits_t.detach().numpy()).max():.2e}, "
          f"loss numpy {loss_np:.10f} torch {loss_t.item():.10f}")
    worst = max(np.abs(as_torch_layout(n, g) - tp[n].grad.numpy()).max() / (np.abs(tp[n].grad.numpy()).max() + 1e-30)
                for n, (_, g) in zip(names, m_np.params()))
    print(f"gradients vs torch: {len(names)} tensors, worst max|diff|/max|grad| {worst:.2e}")

    opt_np = gpt.AdamW(m_np.params(), lr=1e-3)
    opt_t = torch.optim.AdamW(m_t.parameters(), lr=1e-3)
    opt_np.step()
    opt_t.step()
    worst_p = max(np.abs(as_torch_layout(n, p) - tp[n].detach().numpy()).max()
                  for n, (p, _) in zip(names, m_np.params()))
    print(f"parameters after one AdamW step: max |diff| {worst_p:.2e}")


if __name__ == "__main__":
    finite_difference_check()
    torch_check()
