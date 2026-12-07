# gnn-numpy

Graph neural networks from scratch in NumPy: a two-layer GCN, a GraphSAGE-style
mean-aggregation layer, hand-written backward passes for both, and
semi-supervised node classification on a planted-partition graph where the
experiments measure what the edges actually buy.

## The math

A GCN layer computes Z = Ahat @ H @ W, where Ahat = D^-1/2 (A + I) D^-1/2 is
the symmetrically normalized adjacency with self loops. Because Ahat is
symmetric, the backward pass stays symmetric too:

    dW = H^T Ahat dZ
    dH = Ahat dZ W^T

The SAGE layer keeps each node's own features and adds the averaged
neighborhood on a second weight: Z = H W1 + (D^-1 A H) W2. Row normalization
is not symmetric, so the input gradient has to carry the transpose:

    dW1 = H^T dZ
    dW2 = (D^-1 A H)^T dZ
    dH  = dZ W1^T + (D^-1 A)^T (dZ W2^T)

Both are checked against central differences in the tests, not once at one
hand-picked point but at every weight of both full models, including the
paths through two stacked layers and a ReLU.

## What is here

- `gnn/graph.py`: the two propagation matrices and the dataset generator, a
  stochastic block model whose features carry real but incomplete class
  information, so a features-only model is decent and the graph is what
  closes the gap.
- `gnn/layers.py`: the two layers with their backward passes, softmax cross
  entropy on a labeled subset, and Adam with decoupled weight decay.
- `gnn/model.py`: GCN and SAGE stacks of any depth, plus the training loop,
  which keeps the checkpoint with the best validation accuracy.
- `gnn/gradcheck.py`: the finite-difference helper the tests share.
- `tests/`: normalization properties, per-layer and full-model gradient
  checks, and a training smoke test.
- `train.py`: the experiment table below, averaged over five dataset seeds.

## Results

Test accuracy on the planted-partition dataset, mean and standard deviation
over five seeds, 20 labeled nodes out of 240:

| model                        | test accuracy  |
|------------------------------|----------------|
| GCN, 2 layers                | 0.996 +- 0.004 |
| GCN, 2 layers, edges removed | 0.864 +- 0.050 |
| GCN, 3 layers                | 0.997 +- 0.007 |
| SAGE, 2 layers               | 0.996 +- 0.002 |
| logistic, features only      | 0.871 +- 0.053 |

The two baselines without edges agree at about 87 percent, which is a useful
sanity check in itself: the MLP (GCN with the adjacency replaced by the
identity) and plain logistic regression both read only the features, and they
land in the same place. Any propagation scheme, GCN or SAGE, closes the gap to
essentially perfect on this data.

What the table does not show is degradation with depth. Three layers score the
same as two here. Over-smoothing is a story about long-range averaging on
graphs with hundreds of hops or poorly mixed spectra, and a 240-node block
model with strong within-community structure is the wrong place to look for
it. That limit is stated plainly rather than buried.

## Running it

    python3 train.py
    python3 -m unittest tests.test_gnn -v

Requires NumPy and Python 3.10+. Everything is dense arrays, sized for graphs
in the hundreds of nodes, which is the honest scope of hand-written backward
passes; no sparse path is included because none was needed for these numbers.
