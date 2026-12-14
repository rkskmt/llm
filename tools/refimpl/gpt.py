# Reference implementation of the course's final model: a character-level GPT
# in NumPy, every backward pass written out.  This file IS the pedagogical
# target: each class appears in a deck (Linear / Embedding / ReLU /
# cross_entropy -> embeddings, mlp-lm; Head -> attention-qkv, position-mask;
# MultiHead / FeedForward -> multihead-ffn; LayerNorm / Block / GPT ->
# transformer-block; AdamW / save / load -> gpt-training; generate -> sampling).
# Keep it plain: float64, the global np.random state, no dropout, ReLU only,
# one Linear per head.  gpt_torch.py is the same model in PyTorch; run
# check_grad.py after changing anything here.
#
# Every layer keeps what its forward pass saw, and its backward pass returns
# the gradient for its input and stores the gradients of its parameters.
# params() lists (value, gradient) pairs for the optimizer.

import numpy as np


class Linear:
    def __init__(self, n_in, n_out, bias=True):
        k = 1 / np.sqrt(n_in)                      # 入力が多いほど小さな値から始める
        self.W = np.random.uniform(-k, k, (n_in, n_out))
        self.dW = np.zeros_like(self.W)
        self.b = np.random.uniform(-k, k, n_out) if bias else None
        self.db = np.zeros_like(self.b) if bias else None

    def params(self):
        return [(self.W, self.dW)] + ([(self.b, self.db)] if self.b is not None else [])

    def forward(self, x):
        self.x = x
        y = x @ self.W
        return y + self.b if self.b is not None else y

    def backward(self, dy):
        n_in, n_out = self.W.shape
        self.dW[...] = self.x.reshape(-1, n_in).T @ dy.reshape(-1, n_out)
        if self.b is not None:
            self.db[...] = dy.reshape(-1, n_out).sum(axis=0)
        return dy @ self.W.T


class Embedding:
    def __init__(self, n, d):
        self.W = np.random.randn(n, d)
        self.dW = np.zeros_like(self.W)

    def params(self):
        return [(self.W, self.dW)]

    def forward(self, idx):
        self.idx = idx
        return self.W[idx]                          # 表引き

    def backward(self, dy):
        self.dW[...] = 0
        np.add.at(self.dW, self.idx, dy)            # 引いた行にだけ勾配を足す


class ReLU:
    def params(self):
        return []

    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dy):
        return dy * self.mask


class LayerNorm:
    def __init__(self, d, eps=1e-5):
        self.gamma, self.beta = np.ones(d), np.zeros(d)
        self.dgamma, self.dbeta = np.zeros(d), np.zeros(d)
        self.eps = eps

    def params(self):
        return [(self.gamma, self.dgamma), (self.beta, self.dbeta)]

    def forward(self, x):
        mu = x.mean(axis=-1, keepdims=True)
        self.sigma = np.sqrt(x.var(axis=-1, keepdims=True) + self.eps)
        self.xh = (x - mu) / self.sigma             # 平均0・標準偏差1
        return self.gamma * self.xh + self.beta

    def backward(self, dy):
        d = dy.shape[-1]
        self.dgamma[...] = (dy * self.xh).reshape(-1, d).sum(axis=0)
        self.dbeta[...] = dy.reshape(-1, d).sum(axis=0)
        g = dy * self.gamma
        return (g - g.mean(axis=-1, keepdims=True)
                - self.xh * (g * self.xh).mean(axis=-1, keepdims=True)) / self.sigma


def softmax(s):
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def cross_entropy(logits, targets):
    """Mean cross-entropy, and its gradient for the logits (P - Y, averaged)."""
    V = logits.shape[-1]
    P = softmax(logits.reshape(-1, V))
    t = targets.reshape(-1)
    n = len(t)
    loss = -np.log(P[np.arange(n), t]).mean()
    P[np.arange(n), t] -= 1                         # P - Y
    return loss, (P / n).reshape(logits.shape)


class Head:
    """One head of masked self-attention."""

    def __init__(self, n_embd, head_size, block_size):
        self.query = Linear(n_embd, head_size, bias=False)
        self.key = Linear(n_embd, head_size, bias=False)
        self.value = Linear(n_embd, head_size, bias=False)
        self.tril = np.tril(np.ones((block_size, block_size), dtype=bool))

    def params(self):
        return self.query.params() + self.key.params() + self.value.params()

    def forward(self, x):
        T = x.shape[1]
        self.q, self.k, self.v = self.query.forward(x), self.key.forward(x), self.value.forward(x)
        self.scale = 1 / np.sqrt(self.k.shape[-1])
        s = self.q @ self.k.swapaxes(-1, -2) * self.scale          # 関連度
        s = np.where(self.tril[:T, :T], s, -np.inf)                # 未来は見ない
        self.w = softmax(s)                                        # 割合にする
        return self.w @ self.v                                     # 重み付き平均

    def backward(self, dout):
        dw = dout @ self.v.swapaxes(-1, -2)
        dv = self.w.swapaxes(-1, -2) @ dout
        ds = self.w * (dw - (dw * self.w).sum(axis=-1, keepdims=True)) * self.scale
        dq, dk = ds @ self.k, ds.swapaxes(-1, -2) @ self.q
        # x は query・key・value の3か所で使ったので、勾配を足す
        return self.query.backward(dq) + self.key.backward(dk) + self.value.backward(dv)


class MultiHead:
    """Several heads in parallel, concatenated."""

    def __init__(self, n_embd, n_head, block_size):
        self.head_size = n_embd // n_head
        self.heads = [Head(n_embd, self.head_size, block_size) for _ in range(n_head)]
        self.proj = Linear(n_embd, n_embd)

    def params(self):
        return [p for h in self.heads for p in h.params()] + self.proj.params()

    def forward(self, x):
        return self.proj.forward(np.concatenate([h.forward(x) for h in self.heads], axis=-1))

    def backward(self, dy):
        dcat = self.proj.backward(dy)
        hs = self.head_size
        return sum(h.backward(dcat[..., i * hs:(i + 1) * hs]) for i, h in enumerate(self.heads))


class FeedForward:
    def __init__(self, n_embd):
        self.l1, self.relu, self.l2 = Linear(n_embd, 4 * n_embd), ReLU(), Linear(4 * n_embd, n_embd)

    def params(self):
        return self.l1.params() + self.l2.params()

    def forward(self, x):
        return self.l2.forward(self.relu.forward(self.l1.forward(x)))

    def backward(self, dy):
        return self.l1.backward(self.relu.backward(self.l2.backward(dy)))


class Block:
    def __init__(self, n_embd, n_head, block_size):
        self.sa = MultiHead(n_embd, n_head, block_size)
        self.ff = FeedForward(n_embd)
        self.ln1, self.ln2 = LayerNorm(n_embd), LayerNorm(n_embd)

    def params(self):
        return self.sa.params() + self.ff.params() + self.ln1.params() + self.ln2.params()

    def forward(self, x):
        x = x + self.sa.forward(self.ln1.forward(x))   # 残差接続
        x = x + self.ff.forward(self.ln2.forward(x))
        return x

    def backward(self, dy):
        # 残差接続：足し算の両側に同じ勾配が流れ、戻ってきた勾配と足される
        dy = dy + self.ln2.backward(self.ff.backward(dy))
        dy = dy + self.ln1.backward(self.sa.backward(dy))
        return dy


class GPT:
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size):
        self.block_size = block_size
        self.tok_emb = Embedding(vocab_size, n_embd)
        self.pos_emb = Embedding(block_size, n_embd)
        self.blocks = [Block(n_embd, n_head, block_size) for _ in range(n_layer)]
        self.ln_f = LayerNorm(n_embd)
        self.head = Linear(n_embd, vocab_size)

    def params(self):
        return (self.tok_emb.params() + self.pos_emb.params()
                + [p for b in self.blocks for p in b.params()]
                + self.ln_f.params() + self.head.params())

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok_emb.forward(idx) + self.pos_emb.forward(np.arange(T))
        for b in self.blocks:
            x = b.forward(x)
        return self.head.forward(self.ln_f.forward(x))   # (B, T, vocab) のスコア

    def backward(self, dlogits):
        dx = self.ln_f.backward(self.head.backward(dlogits))
        for b in reversed(self.blocks):
            dx = b.backward(dx)
        self.tok_emb.backward(dx)
        self.pos_emb.backward(dx.sum(axis=0))      # 位置の表はバッチの全文で共有

    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            logits = self.forward(idx[:, -self.block_size:])[:, -1, :] / temperature
            if top_k is not None:
                kth = np.sort(logits, axis=-1)[:, [-top_k]]
                logits = np.where(logits < kth, -np.inf, logits)
            probs = softmax(logits)
            nxt = np.array([[np.random.choice(len(p), p=p)] for p in probs])
            idx = np.concatenate([idx, nxt], axis=1)
        return idx


class AdamW:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        self.params, self.lr, self.eps, self.wd = params, lr, eps, weight_decay
        self.b1, self.b2 = betas
        self.m = [np.zeros_like(p) for p, _ in params]
        self.v = [np.zeros_like(p) for p, _ in params]
        self.t = 0

    def step(self):
        self.t += 1
        for (p, g), m, v in zip(self.params, self.m, self.v):
            p *= 1 - self.lr * self.wd                 # 重みを少し0に近づける
            m[...] = self.b1 * m + (1 - self.b1) * g   # 勾配の移動平均
            v[...] = self.b2 * v + (1 - self.b2) * g ** 2
            m_hat = m / (1 - self.b1 ** self.t)
            v_hat = v / (1 - self.b2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


CFG_KEYS = ["n_embd", "n_head", "n_layer", "block_size"]


def save(path, model, chars, cfg):
    # stored as float32: half the file size, and the decks never need more digits
    np.savez(path, vocab="".join(chars), **{k: cfg[k] for k in CFG_KEYS},
             **{f"param{i}": p.astype(np.float32) for i, (p, _) in enumerate(model.params())})


def load(path):
    d = np.load(path)
    chars = list(str(d["vocab"]))
    cfg = {k: int(d[k]) for k in CFG_KEYS}
    model = GPT(vocab_size=len(chars), **cfg)
    for i, (p, _) in enumerate(model.params()):
        p[...] = d[f"param{i}"]
    return model, chars, cfg
