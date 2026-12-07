"""Graph utilities and a stochastic block model dataset for semi-supervised
node classification."""

import numpy as np


def normalize_adjacency(A):
    """D^-1/2 (A + I) D^-1/2, the GCN propagation matrix.

    Returns (Ahat, deg). Ahat stays symmetric, which the backward pass of
    GCNLayer relies on.
    """
    n = A.shape[0]
    A = np.asarray(A, dtype=np.float64)
    Atil = A + np.eye(n)
    deg = Atil.sum(axis=1)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    Dm = np.diag(inv_sqrt)
    return Dm @ Atil @ Dm, deg


def row_normalize(A):
    """D^-1 A: each node's neighborhood averaged, used by the SAGE layer.

    Isolated nodes get an all-zero row instead of a division by zero.
    """
    A = np.asarray(A, dtype=np.float64)
    deg = A.sum(axis=1)
    inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
    return A * inv[:, None]


def sbm_dataset(n_per_class=60, n_classes=4, p_in=0.30, p_out=0.02, dim=16,
                signal=0.9, noise=1.0, label_per_class=5, val_per_class=10,
                seed=0):
    """A planted-partition graph plus Gaussian features near class means.

    The features carry real but incomplete class information, so a
    features-only model is decent and the graph is what closes the gap.
    That split is the whole point of the experiments in train.py.
    """
    rng = np.random.default_rng(seed)
    n = n_per_class * n_classes
    y = np.repeat(np.arange(n_classes), n_per_class)

    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            p = p_in if y[i] == y[j] else p_out
            if rng.random() < p:
                A[i, j] = A[j, i] = 1.0

    means = rng.normal(size=(n_classes, dim)) * signal
    X = means[y] + rng.normal(scale=noise, size=(n, dim))

    train = np.zeros(n, dtype=bool)
    val = np.zeros(n, dtype=bool)
    for c in range(n_classes):
        idx = np.where(y == c)[0]
        chosen = rng.choice(idx, size=label_per_class + val_per_class,
                            replace=False)
        train[chosen[:label_per_class]] = True
        val[chosen[label_per_class:]] = True
    test = ~(train | val)

    return {"X": X, "A": A, "y": y, "train": train, "val": val, "test": test}
