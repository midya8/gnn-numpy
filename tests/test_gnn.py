"""Tests for the layers, the normalization and the gradient math."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnn.graph import normalize_adjacency, row_normalize, sbm_dataset
from gnn.layers import GCNLayer, SAGELayer
from gnn.model import GCN, SAGE, accuracy, fit
from gnn.gradcheck import numeric_grad, rel_error


def random_sym_graph(rng, n, p):
    A = (rng.random((n, n)) < p).astype(float)
    A = np.triu(A, 1)
    return A + A.T


class TestNormalization(unittest.TestCase):
    def test_symmetric(self):
        rng = np.random.default_rng(0)
        A = random_sym_graph(rng, 20, 0.2)
        Ahat, _ = normalize_adjacency(A)
        self.assertTrue(np.allclose(Ahat, Ahat.T, atol=1e-12))

    def test_row_sums(self):
        rng = np.random.default_rng(1)
        A = random_sym_graph(rng, 12, 0.3)
        An = row_normalize(A)
        deg = A.sum(axis=1)
        for i in range(12):
            if deg[i] > 0:
                self.assertAlmostEqual(An[i].sum(), 1.0, places=12)
            else:
                self.assertEqual(An[i].sum(), 0.0)


class TestLayers(unittest.TestCase):
    def test_gcn_layer_grads(self):
        rng = np.random.default_rng(2)
        l = GCNLayer(4, 3, rng)
        H = rng.normal(size=(7, 4))
        Ahat, _ = normalize_adjacency(random_sym_graph(rng, 7, 0.4))
        dZ = rng.normal(size=(7, 3))
        f = lambda: float((l.forward(H, Ahat) * dZ).sum())
        f()
        l.backward(dZ)
        self.assertLess(rel_error(l.W.grad, numeric_grad(f, l.W)), 1e-6)
        self.assertLess(rel_error(
            Ahat @ dZ @ l.W.T, numeric_grad(f, H)), 1e-6)

    def test_sage_layer_grads(self):
        rng = np.random.default_rng(3)
        l = SAGELayer(4, 3, rng)
        H = rng.normal(size=(7, 4))
        DinvA = row_normalize(random_sym_graph(rng, 7, 0.4))
        dZ = rng.normal(size=(7, 3))
        f = lambda: float((l.forward(H, DinvA) * dZ).sum())
        f()
        l.backward(dZ)
        self.assertLess(rel_error(l.W1.grad, numeric_grad(f, l.W1)), 1e-6)
        self.assertLess(rel_error(l.W2.grad, numeric_grad(f, l.W2)), 1e-6)
        fH = lambda: float((l.forward(H, DinvA) * np.ones((7, 3))).sum())
        l.forward(H, DinvA)
        dH = l.backward(np.ones((7, 3)))
        self.assertLess(rel_error(dH, numeric_grad(fH, H)), 1e-6)


class TestModels(unittest.TestCase):
    def _check_model_grads(self, model, prop, data):
        y, mask = data["y"], data["train"]
        model.loss_and_grads(data["X"], prop, y, mask)
        for layer in model.layers:
            for w in ([layer.W] if hasattr(layer, "W")
                      else [layer.W1, layer.W2]):
                f = lambda: model.loss_and_grads(data["X"], prop, y, mask)
                g = numeric_grad(f, w, eps=1e-5)
                self.assertLess(rel_error(w.grad, g), 5e-4)
                model.zero_grads()

    def test_gcn_model_grads(self):
        rng = np.random.default_rng(4)
        data = sbm_dataset(n_per_class=6, n_classes=3, dim=4,
                           label_per_class=2, val_per_class=2, seed=9)
        Ahat, _ = normalize_adjacency(data["A"])
        self._check_model_grads(GCN(data["X"].shape[1], 8, 3, rng), Ahat, data)

    def test_sage_model_grads(self):
        rng = np.random.default_rng(5)
        data = sbm_dataset(n_per_class=6, n_classes=3, dim=4,
                           label_per_class=2, val_per_class=2, seed=11)
        DinvA = row_normalize(data["A"])
        self._check_model_grads(SAGE(data["X"].shape[1], 8, 3, rng), DinvA,
                                data)

    def test_training_beats_chance(self):
        data = sbm_dataset(seed=0)
        rng = np.random.default_rng(0)
        Ahat, _ = normalize_adjacency(data["A"])
        model = GCN(data["X"].shape[1], 16, 4, rng)
        fit(model, data, Ahat, epochs=150)
        self.assertGreater(accuracy(model, data, Ahat, data["test"]), 0.30)


if __name__ == "__main__":
    unittest.main()
