"""Two models built from the layers, plus training and evaluation loops."""

import numpy as np

from .layers import Adam, GCNLayer, SAGELayer, relu, relu_grad, \
    softmax_cross_entropy


class GCN:
    """A stack of GCN layers, ReLU between, softmax readout on top.

    hidden_layers=1 gives the classic two-layer GCN (one hidden, one
    readout); 2 gives the three-layer version used for the
    over-smoothing ablation.
    """

    def __init__(self, in_dim, hidden, n_classes, rng, hidden_layers=1):
        dims = [in_dim] + [hidden] * hidden_layers + [n_classes]
        self.layers = [GCNLayer(dims[i], dims[i + 1], rng)
                       for i in range(len(dims) - 1)]
        self.params = [l.W for l in self.layers]
        self.n_hidden = hidden_layers

    def forward(self, X, Ahat):
        self.acts = [X]
        H = X
        for i, l in enumerate(self.layers):
            Z = l.forward(H, Ahat)
            if i < len(self.layers) - 1:
                self.acts.append(Z)
                H = relu(Z)
            else:
                H = Z
        self.logits = H
        return H

    def loss_and_grads(self, X, Ahat, y, mask):
        logits = self.forward(X, Ahat)
        loss, dlogits = softmax_cross_entropy(logits, y, mask)
        dH = dlogits
        for i in reversed(range(len(self.layers))):
            dH = self.layers[i].backward(dH)
            if i > 0:
                dH = dH * relu_grad(self.acts[i])
        return loss

    def zero_grads(self):
        for p in self.params:
            p.grad = None


class SAGE:
    """Same shape as GCN but each layer keeps its own features and adds the
    mean-aggregated neighborhood on a second weight."""

    def __init__(self, in_dim, hidden, n_classes, rng, hidden_layers=1):
        dims = [in_dim] + [hidden] * hidden_layers + [n_classes]
        self.layers = [SAGELayer(dims[i], dims[i + 1], rng)
                       for i in range(len(dims) - 1)]
        self.params = [w for l in self.layers for w in (l.W1, l.W2)]
        self.n_hidden = hidden_layers

    def forward(self, X, DinvA):
        self.acts = [X]
        H = X
        for i, l in enumerate(self.layers):
            Z = l.forward(H, DinvA)
            if i < len(self.layers) - 1:
                self.acts.append(Z)
                H = relu(Z)
            else:
                H = Z
        self.logits = H
        return H

    def loss_and_grads(self, X, DinvA, y, mask):
        logits = self.forward(X, DinvA)
        loss, dlogits = softmax_cross_entropy(logits, y, mask)
        dH = dlogits
        for i in reversed(range(len(self.layers))):
            dH = self.layers[i].backward(dH)
            if i > 0:
                dH = dH * relu_grad(self.acts[i])
        return loss

    def zero_grads(self):
        for p in self.params:
            p.grad = None


def accuracy(model, data, prop, mask):
    logits = model.forward(data["X"], prop)
    pred = logits.argmax(axis=1)
    sel = np.where(mask)[0]
    return float((pred[sel] == data["y"][sel]).mean())


def fit(model, data, prop, epochs=200, lr=0.05, weight_decay=5e-4):
    opt = Adam(model.params, lr=lr, weight_decay=weight_decay)
    y = data["y"]
    best_val, best_state = -1.0, None
    for epoch in range(epochs):
        model.loss_and_grads(data["X"], prop, y, data["train"])
        opt.step()
        model.zero_grads()
        val_acc = accuracy(model, data, prop, data["val"])
        if val_acc > best_val:
            best_val = val_acc
            best_state = [np.array(p) for p in model.params]
    for p, s in zip(model.params, best_state):
        p[...] = s
    return best_val
