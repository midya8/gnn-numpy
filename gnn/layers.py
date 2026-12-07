"""Message passing layers with hand-written backward passes."""

import numpy as np


def relu(z):
    return np.maximum(z, 0.0)


def relu_grad(z):
    return (z > 0).astype(np.float64)


class Param(np.ndarray):
    """ndarray carrying a .grad slot so layers can hand gradients back."""

    def __new__(cls, arr):
        obj = np.asarray(arr).view(cls)
        obj.grad = None
        return obj


def uniform_param(rng, in_dim, out_dim):
    bound = np.sqrt(6.0 / (in_dim + out_dim))
    return Param(rng.uniform(-bound, bound, size=(in_dim, out_dim)))


class GCNLayer:
    """Z = Ahat @ H @ W with Ahat symmetric (see normalize_adjacency).

    Backward:
      dW = H^T Ahat dZ          (Ahat symmetric, so Ahat^T = Ahat)
      dH = Ahat dZ W^T
    """

    def __init__(self, in_dim, out_dim, rng):
        self.W = uniform_param(rng, in_dim, out_dim)
        self.cache = None

    def forward(self, H, Ahat):
        self.cache = (H, Ahat)
        return Ahat @ H @ self.W

    def backward(self, dZ):
        H, Ahat = self.cache
        self.dW = H.T @ (Ahat @ dZ)
        self.W.grad = self.dW
        return Ahat @ (dZ @ self.W.T)


class SAGELayer:
    """Z = H W1 + (D^-1 A H) W2, the GraphSAGE mean-aggregation form.

    D^-1 A is not symmetric, so the input gradient keeps its transpose:
      dW1 = H^T dZ
      dW2 = (D^-1 A H)^T dZ
      dH  = dZ W1^T + (D^-1 A)^T (dZ W2^T)
    """

    def __init__(self, in_dim, out_dim, rng):
        self.W1 = uniform_param(rng, in_dim, out_dim)
        self.W2 = uniform_param(rng, in_dim, out_dim)
        self.cache = None

    def forward(self, H, DinvA):
        self.cache = (H, DinvA)
        return H @ self.W1 + (DinvA @ H) @ self.W2

    def backward(self, dZ):
        H, DinvA = self.cache
        self.dW1 = H.T @ dZ
        self.dW2 = (DinvA @ H).T @ dZ
        self.W1.grad, self.W2.grad = self.dW1, self.dW2
        return dZ @ self.W1.T + DinvA.T @ (dZ @ self.W2.T)


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def softmax_cross_entropy(logits, y, mask):
    """Mean cross entropy over masked rows, gradient in logits space."""
    sel = np.where(mask)[0]
    probs = softmax(logits)
    loss = -np.mean(np.log(probs[sel, y[sel]] + 1e-12))
    dlogits = np.zeros_like(logits)
    dlogits[sel] = probs[sel]
    dlogits[sel, y[sel]] -= 1.0
    dlogits[sel] /= len(sel)
    return loss, dlogits


class Adam:
    def __init__(self, params, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8,
                 weight_decay=0.0):
        self.params = list(params)
        self.lr = lr
        self.b1, self.b2, self.eps, self.wd = beta1, beta2, eps, weight_decay
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            g = p.grad
            if self.wd:
                g = g + self.wd * p
            self.m[i] *= self.b1
            self.m[i] += (1 - self.b1) * g
            self.v[i] *= self.b2
            self.v[i] += (1 - self.b2) * g * g
            mhat = self.m[i] / (1 - self.b1 ** self.t)
            vhat = self.v[i] / (1 - self.b2 ** self.t)
            p[...] = p - self.lr * mhat / (np.sqrt(vhat) + self.eps)
