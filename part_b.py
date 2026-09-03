"""
COL 774 - Assignment 1, Part 2(b): Class imbalance.

Four models, all trained with mini-batch AdaGrad using Part (a)'s protocol
(T=200, eta=0.3, batch=32, eps=1e-8, seed=774):

    baseline      - plain cross-entropy
    classweight   - inverse-frequency weights alpha_k = n / (3 n_k),
                    normalised within each mini-batch
    classweight2  - same but with alpha_k ** 0.3
    focal         - multiclass focal loss, gamma = 2.0, alpha'_k = alpha_k ** 0.5

Usage:
    python3 part_b.py part_ab_train.csv part_ab_test_public.csv <method> \
        predictions.txt weights.txt
"""

"""
python3 part_b.py part_ab_train.csv part_ab_test_public.csv baseline     predictions_baseline.txt     weights_baseline.txt
python3 part_b.py part_ab_train.csv part_ab_test_public.csv classweight  predictions_classweight.txt  weights_classweight.txt
python3 part_b.py part_ab_train.csv part_ab_test_public.csv classweight2 predictions_classweight2.txt weights_classweight2.txt
python3 part_b.py part_ab_train.csv part_ab_test_public.csv focal        predictions_focal.txt        weights_focal.txt
"""

import sys
import numpy as np
import pandas as pd

NUM_CLASSES = 3
SEED = 774
EPOCHS = 200
LR = 0.3
BATCH_SIZE = 32
ADA_EPS = 1e-8
GAMMA = 2.0
P_CLIP = 1e-12

META_COLS = {"release_id", "release id", "label"}


def get_feature_columns(df):
    return [c for c in df.columns if c.strip() not in META_COLS]


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    Z = np.clip(Z, -60.0, 0.0)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def one_hot(y, k=NUM_CLASSES):
    Y = np.zeros((y.shape[0], k), dtype=np.float64)
    Y[np.arange(y.shape[0]), y] = 1.0
    return Y


def class_alphas(y):
    """alpha_k = n / (3 * n_k) for k in {0, 1, 2}."""
    n = y.shape[0]
    counts = np.bincount(y, minlength=NUM_CLASSES).astype(np.float64)
    return n / (NUM_CLASSES * counts)


def weighted_ce_gradient(XB, YB, alphaB, W, b):
    """Class-weighted cross-entropy gradient, weights normalised within batch:
    gW = X_B^T ((P_B - Y_B) * alpha_B / sum(alpha_B))."""
    PB = softmax(XB @ W + b)
    coef = (alphaB / alphaB.sum())[:, None]
    diff = (PB - YB) * coef
    return XB.T @ diff, diff.sum(axis=0)


def focal_gradient(XB, YB, alphaB, W, b):
    """Multiclass focal-loss gradient, averaged over the batch:
    dL_i/dz_k = a'_t (1-p_t)^(g-1) [ (1-p_t) - g p_t log p_t ] (p_k - 1[k=t])."""
    PB = softmax(XB @ W + b)
    pt = np.clip((PB * YB).sum(axis=1), P_CLIP, 1.0 - P_CLIP)
    factor = alphaB * (1.0 - pt) ** (GAMMA - 1.0) * (
        (1.0 - pt) - GAMMA * pt * np.log(pt)
    )
    diff = factor[:, None] * (PB - YB)
    m = XB.shape[0]
    return XB.T @ diff / m, diff.sum(axis=0) / m


def train(X, y, method):
    n, d = X.shape
    Y = one_hot(y)
    W = np.zeros((d, NUM_CLASSES), dtype=np.float64)
    b = np.zeros(NUM_CLASSES, dtype=np.float64)
    GW = np.zeros_like(W)
    Gb = np.zeros_like(b)

    alpha_k = class_alphas(y)
    if method == "baseline":
        per_ex = np.ones(n, dtype=np.float64)   # reduces exactly to Part (a)
        grad_fn = weighted_ce_gradient
    elif method == "classweight":
        per_ex = alpha_k[y]
        grad_fn = weighted_ce_gradient
    elif method == "classweight2":
        per_ex = alpha_k[y] ** 0.3
        grad_fn = weighted_ce_gradient
    elif method == "focal":
        per_ex = alpha_k[y] ** 0.5              # alpha'_{y_i}
        grad_fn = focal_gradient
    else:
        raise ValueError(f"Unknown method: {method}")

    rng = np.random.default_rng(SEED)
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for start in range(0, n, BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            gW, gb = grad_fn(X[idx], Y[idx], per_ex[idx], W, b)
            GW += gW * gW
            Gb += gb * gb
            W -= LR * gW / (np.sqrt(GW) + ADA_EPS)
            b -= LR * gb / (np.sqrt(Gb) + ADA_EPS)
    return W, b


def write_weights(path, W, b):
    with open(path, "w") as f:
        f.write(",".join(f"{v:.17g}" for v in b) + "\n")
        for row in W:
            f.write(",".join(f"{v:.17g}" for v in row) + "\n")


def write_predictions(path, P):
    with open(path, "w") as f:
        for row in P:
            f.write(",".join(f"{v:.17g}" for v in row) + "\n")


def main():
    train_path, test_path, method, pred_path, weights_path = sys.argv[1:6]

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    feat_cols = get_feature_columns(train_df)
    X_train = train_df[feat_cols].to_numpy(dtype=np.float64)
    y_train = train_df["label"].to_numpy(dtype=np.int64)
    X_test = test_df[feat_cols].to_numpy(dtype=np.float64)

    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0)
    sigma[sigma == 0.0] = 1.0
    X_train = (X_train - mu) / sigma
    X_test = (X_test - mu) / sigma

    W, b = train(X_train, y_train, method)

    P_test = softmax(X_test @ W + b)
    write_predictions(pred_path, P_test)
    write_weights(weights_path, W, b)


if __name__ == "__main__":
    main()
