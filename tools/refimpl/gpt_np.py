# NumPy version of the course's final model: the character-level GPT of
# gpt.py, with every backward pass written out instead of left to autograd.
# Same structure and the same default initialisation as the PyTorch classes
# (Linear: U(-1/sqrt(n_in), 1/sqrt(n_in)); Embedding: N(0, 1); LayerNorm: 1, 0),
# so the two train alike.  check_grad_np.py verifies every gradient here
# against finite differences and against PyTorch.
#
# Each layer keeps what its forward pass saw and returns, from backward, the
# gradient with respect to its input; parameter gradients are added to
# Param.grad.  A value used in two places (x feeding query, key and value; the
# residual connection) gets the sum of the gradients that come back.

import math

import numpy as np

DTYPE = np.float32


class Param:
    def __init__(self, value):
        self.value = value.astype(DTYPE)
        self.grad = np.zeros_like(self.value)


class Module:
    def parameters(self):
        ps = []
        for v in vars(self).values():
            if isinstance(v, Param):
                ps.append(v)
            elif isinstance(v, Module):
                ps += v.parameters()
            elif isinstance(v, list):
                for m in v:
                    if isinstance(m, Module):
                        ps += m.parameters()
        return ps

    def zero_grad(self):
        for p in self.parameters():
            p.grad[...] = 0


class Linear(Module):
    def __init__(self, n_in, n_out, rng, bias=True):
        bound = 1 / np.sqrt(n_in)
        self.W = Param(rng.uniform(-bound, bound, (n_in, n_out)))
        self.b = Param(rng.uniform(-bound, bound, n_out)) if bias else None

    def forward(self, x):
        self.x = x
        y = x @ self.W.value
        return y + self.b.value if self.b is not None else y

    def backward(self, dy):
        n_in, n_out = self.W.value.shape
        self.W.grad += self.x.reshape(-1, n_in).T @ dy.reshape(-1, n_out)
        if self.b is not None:
            self.b.grad += dy.reshape(-1, n_out).sum(axis=0)
        return dy @ self.W.value.T


class Embedding(Module):
    def __init__(self, n, d, rng):
        self.W = Param(rng.standard_normal((n, d)))

    def forward(self, idx):
        self.idx = idx
        return self.W.value[idx]

    def backward(self, dy):
        np.add.at(self.W.grad, self.idx, dy)   # 引いた行にだけ勾配を足す


class ReLU(Module):
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dy):
        return dy * self.mask


class LayerNorm(Module):
    def __init__(self, d, eps=1e-5):
        self.gamma = Param(np.ones(d))
        self.beta = Param(np.zeros(d))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(axis=-1, keepdims=True)
        self.sigma = np.sqrt(x.var(axis=-1, keepdims=True) + self.eps)
        self.xh = (x - mu) / self.sigma              # 平均0・標準偏差1
        return self.gamma.value * self.xh + self.beta.value

    def backward(self, dy):
        d = dy.shape[-1]
        self.gamma.grad += (dy * self.xh).reshape(-1, d).sum(axis=0)
        self.beta.grad += dy.reshape(-1, d).sum(axis=0)
        g = dy * self.gamma.value
        return (g - g.mean(axis=-1, keepdims=True)
                - self.xh * (g * self.xh).mean(axis=-1, keepdims=True)) / self.sigma


def softmax(s):
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class Head(Module):
    """One head of masked self-attention."""

    def __init__(self, n_embd, head_size, block_size, rng):
        self.query = Linear(n_embd, head_size, rng, bias=False)
        self.key = Linear(n_embd, head_size, rng, bias=False)
        self.value = Linear(n_embd, head_size, rng, bias=False)
        self.tril = np.tril(np.ones((block_size, block_size), dtype=bool))

    def forward(self, x):
        T = x.shape[1]
        self.q, self.k, self.v = self.query.forward(x), self.key.forward(x), self.value.forward(x)
        self.scale = 1 / math.sqrt(self.k.shape[-1])   # Python の float（配列の型を変えない）
        s = self.q @ self.k.transpose(0, 2, 1) * self.scale        # 関連度
        s = np.where(self.tril[:T, :T], s, s.dtype.type(-np.inf))  # 未来は見ない
        self.w = softmax(s)                                        # 割合にする
        return self.w @ self.v                                     # 重み付き平均

    def backward(self, dout):
        dw = dout @ self.v.transpose(0, 2, 1)
        dv = self.w.transpose(0, 2, 1) @ dout
        ds = self.w * (dw - (dw * self.w).sum(axis=-1, keepdims=True)) * self.scale
        dq = ds @ self.k
        dk = ds.transpose(0, 2, 1) @ self.q
        # x は query・key・value の3か所で使ったので、勾配を足す
        return self.query.backward(dq) + self.key.backward(dk) + self.value.backward(dv)


class MultiHead(Module):
    """Several heads in parallel, concatenated."""

    def __init__(self, n_embd, n_head, block_size, rng):
        self.head_size = n_embd // n_head
        self.heads = [Head(n_embd, self.head_size, block_size, rng) for _ in range(n_head)]
        self.proj = Linear(n_embd, n_embd, rng)

    def forward(self, x):
        return self.proj.forward(np.concatenate([h.forward(x) for h in self.heads], axis=-1))

    def backward(self, dy):
        dcat = self.proj.backward(dy)
        hs = self.head_size
        return sum(h.backward(dcat[..., i * hs:(i + 1) * hs]) for i, h in enumerate(self.heads))


class FeedForward(Module):
    def __init__(self, n_embd, rng):
        self.l1 = Linear(n_embd, 4 * n_embd, rng)
        self.relu = ReLU()
        self.l2 = Linear(4 * n_embd, n_embd, rng)

    def forward(self, x):
        return self.l2.forward(self.relu.forward(self.l1.forward(x)))

    def backward(self, dy):
        return self.l1.backward(self.relu.backward(self.l2.backward(dy)))


class Block(Module):
    def __init__(self, n_embd, n_head, block_size, rng):
        self.sa = MultiHead(n_embd, n_head, block_size, rng)
        self.ff = FeedForward(n_embd, rng)
        self.ln1 = LayerNorm(n_embd)
        self.ln2 = LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa.forward(self.ln1.forward(x))   # 残差接続
        x = x + self.ff.forward(self.ln2.forward(x))
        return x

    def backward(self, dy):
        # 残差接続：足し算の両側に同じ勾配が流れ、戻ってきた勾配と足される
        dy = dy + self.ln2.backward(self.ff.backward(dy))
        dy = dy + self.ln1.backward(self.sa.backward(dy))
        return dy


class GPT(Module):
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, seed=0):
        rng = np.random.default_rng(seed)
        self.block_size = block_size
        self.tok_emb = Embedding(vocab_size, n_embd, rng)
        self.pos_emb = Embedding(block_size, n_embd, rng)
        self.blocks = [Block(n_embd, n_head, block_size, rng) for _ in range(n_layer)]
        self.ln_f = LayerNorm(n_embd)
        self.head = Linear(n_embd, vocab_size, rng)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok_emb.forward(idx) + self.pos_emb.forward(np.arange(T))
        for blk in self.blocks:
            x = blk.forward(x)
        return self.head.forward(self.ln_f.forward(x))   # (B, T, vocab) logits

    def backward(self, dlogits):
        dx = self.ln_f.backward(self.head.backward(dlogits))
        for blk in reversed(self.blocks):
            dx = blk.backward(dx)
        self.tok_emb.backward(dx)
        self.pos_emb.backward(dx.sum(axis=0))   # 位置の表はバッチの全文で共有

    def generate(self, idx, max_new_tokens, rng, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            logits = self.forward(idx[:, -self.block_size:])[:, -1, :] / temperature
            if top_k is not None:
                kth = np.sort(logits, axis=-1)[:, [-top_k]]
                logits = np.where(logits < kth, logits.dtype.type(-np.inf), logits)
            probs = softmax(logits.astype(np.float64))
            nxt = np.array([[rng.choice(probs.shape[-1], p=p)] for p in probs])
            idx = np.concatenate([idx, nxt], axis=1)
        return idx


def cross_entropy(logits, targets):
    """Mean cross-entropy and its gradient with respect to the logits (P - Y)."""
    V = logits.shape[-1]
    p = softmax(logits.reshape(-1, V))
    t = targets.reshape(-1)
    n = len(t)
    loss = -np.log(p[np.arange(n), t]).mean()
    p[np.arange(n), t] -= 1
    return loss, (p / n).reshape(logits.shape)


class AdamW:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        self.params, self.lr, self.eps, self.wd = params, lr, eps, weight_decay
        self.b1, self.b2 = betas
        self.m = [np.zeros_like(p.value) for p in params]
        self.v = [np.zeros_like(p.value) for p in params]
        self.t = 0

    def step(self):
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v):
            p.value *= 1 - self.lr * self.wd
            m[...] = self.b1 * m + (1 - self.b1) * p.grad
            v[...] = self.b2 * v + (1 - self.b2) * p.grad ** 2
            m_hat = m / (1 - self.b1 ** self.t)
            v_hat = v / (1 - self.b2 ** self.t)
            p.value -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
