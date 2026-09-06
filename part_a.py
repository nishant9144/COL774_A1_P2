import sys
import numpy as np
import pandas as pd

NUM_CLASSES = 3
SEED = 774

HYPERPARAMS = {
    "full_batch": (500, 0.3, None),
    "mini_batch": (200, 0.03, 32),
    "sgd":        (30, 0.001, 1),
    "adagrad":    (200, 0.3, 32),
}
ADA_EPS = 1e-8
META_COLS = {"release_id", "label"}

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

def batch_gradient(XB, YB, W, b):
    PB = softmax(XB @ W + b)
    diff = PB - YB
    m = XB.shape[0]
    gW = XB.T @ diff / m
    gb = diff.sum(axis=0) / m
    return gW, gb

def train(X, y, method):
    n, d = X.shape
    Y = one_hot(y)
    W = np.zeros((d, NUM_CLASSES), dtype=np.float64)
    b = np.zeros(NUM_CLASSES, dtype=np.float64)
    epochs, lr, batch_size = HYPERPARAMS[method]

    if method == "full_batch":
        for _ in range(epochs):
            gW, gb = batch_gradient(X, Y, W, b)
            W -= lr * gW
            b -= lr * gb
        return W, b

    rng = np.random.default_rng(SEED)
    GW = np.zeros_like(W)
    Gb = np.zeros_like(b)

    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            gW, gb = batch_gradient(X[idx], Y[idx], W, b)
            if method == "adagrad":
                GW += gW * gW
                Gb += gb * gb
                W -= lr * gW / (np.sqrt(GW) + ADA_EPS)
                b -= lr * gb / (np.sqrt(Gb) + ADA_EPS)
            else:
                W -= lr * gW
                b -= lr * gb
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
    if method not in HYPERPARAMS:
        raise ValueError(f"Unknown method: {method}")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    feat_cols = get_feature_columns(train_df)
    X_train = train_df[feat_cols].to_numpy(dtype=np.float64)
    label_col = "label" if "label" in train_df.columns else "label".strip()
    y_train = train_df[label_col].to_numpy(dtype=np.int64)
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
