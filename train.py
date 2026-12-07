"""Runs the semi-supervised node classification experiments on the SBM.

Each number is the mean and standard deviation of test accuracy over five
dataset seeds. The interesting comparison is not GCN versus other models
but each model against itself with the graph edges removed, which is what
message passing is supposed to be buying.
"""

import numpy as np

from gnn.graph import normalize_adjacency, row_normalize, sbm_dataset
from gnn.layers import Adam, Param, softmax_cross_entropy
from gnn.model import GCN, SAGE, accuracy, fit


def logistic_baseline(data, prop_unused, epochs=300, lr=0.05, wd=5e-4):
    """Features only: a linear softmax classifier, no graph anywhere."""
    X, y = data["X"], data["y"]
    rng = np.random.default_rng(0)
    W = Param(rng.normal(scale=0.1, size=(X.shape[1], y.max() + 1)))
    opt = Adam([W], lr=lr, weight_decay=wd)
    best_val, best_W = -1.0, None
    for _ in range(epochs):
        logits = X @ W
        loss, dlogits = softmax_cross_entropy(logits, y, data["train"])
        W.grad = X.T @ dlogits
        opt.step()
        val_logits = X @ W
        val_pred = val_logits.argmax(axis=1)
        val_acc = float((val_pred[data["val"]] == y[data["val"]]).mean())
        if val_acc > best_val:
            best_val, best_W = val_acc, np.array(W)
    W[...] = best_W
    pred = (X @ W).argmax(axis=1)
    return float((pred[data["test"]] == y[data["test"]]).mean())


def run_one(name, seed, hidden_layers=1, use_graph=True, sage=False):
    data = sbm_dataset(seed=seed)
    rng = np.random.default_rng(seed)
    if sage:
        prop = row_normalize(data["A"])
        model = SAGE(data["X"].shape[1], 16, data["y"].max() + 1, rng,
                     hidden_layers=hidden_layers)
    else:
        Ahat, _ = normalize_adjacency(data["A"])
        prop = Ahat if use_graph else np.eye(len(data["y"]))
        model = GCN(data["X"].shape[1], 16, data["y"].max() + 1, rng,
                    hidden_layers=hidden_layers)
    fit(model, data, prop, epochs=200)
    return accuracy(model, data, prop, data["test"])


def main(seeds=range(5)):
    rows = []
    for name, kwargs in [
        ("GCN (2 layers)", dict(hidden_layers=1)),
        ("GCN, edges removed", dict(hidden_layers=1, use_graph=False)),
        ("GCN (3 layers)", dict(hidden_layers=2)),
        ("SAGE (2 layers)", dict(sage=True)),
    ]:
        accs = [run_one(name, s, **kwargs) for s in seeds]
        rows.append((name, np.mean(accs), np.std(accs)))
        print(f"{name:22s} {np.mean(accs):.3f} +- {np.std(accs):.3f}")

    accs = [logistic_baseline(sbm_dataset(seed=s), None) for s in seeds]
    rows.append(("Logistic, features only", np.mean(accs), np.std(accs)))
    print(f"{'Logistic, features only':22s} {np.mean(accs):.3f} +- "
          f"{np.std(accs):.3f}")

    with open("results.txt", "w") as fh:
        for name, m, s in rows:
            fh.write(f"{name}: {m:.3f} +- {s:.3f} (5 seeds)\n")


if __name__ == "__main__":
    main()
