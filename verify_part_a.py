"""
Verify part_a.py against the reference weight snapshots (epochs 1-5).

Usage:
    python3 verify_part_a.py part_ab_train.csv weight_traces/part_a/ [part_ab_val.csv]

It imports the softmax/one_hot/gradient/hyperparameter code from part_a.py
(so it tests YOUR actual implementation), replays the first 5 epochs of each
method, and reports the max absolute difference vs the reference at every
epoch. Anything below ~1e-8 is a pass. If part_ab_val.csv is supplied and
scikit-learn is installed, it also reports validation Macro-AP for the fully
trained models.
"""

"""
python verify_part_a.py part_ab_train.csv weight_traces/part_a/ part_ab_val.csv
"""

import importlib.util
import os
import sys

import numpy as np
import pandas as pd

TOL = 1e-8


def load_part_a():
    spec = importlib.util.spec_from_file_location("part_a", "part_a.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_snapshot(path):
    M = np.loadtxt(path, delimiter=",")
    return M[1:], M[0]  # W (78x3), b (3,)


def replay_first_epochs(pa, X, Y, method, n_epochs=5):
    """Re-run pa's training loop, yielding (W, b) after each epoch."""
    n, d = X.shape
    W = np.zeros((d, pa.NUM_CLASSES))
    b = np.zeros(pa.NUM_CLASSES)
    _, lr, bs = pa.HYPERPARAMS[method]
    rng = np.random.default_rng(pa.SEED)
    GW, Gb = np.zeros_like(W), np.zeros_like(b)

    for _ in range(n_epochs):
        if method == "full_batch":
            batches = [np.arange(n)]
        else:
            order = rng.permutation(n)
            batches = [order[s:s + bs] for s in range(0, n, bs)]
        for idx in batches:
            gW, gb = pa.batch_gradient(X[idx], Y[idx], W, b)
            if method == "adagrad":
                GW += gW * gW
                Gb += gb * gb
                W -= lr * gW / (np.sqrt(GW) + pa.ADA_EPS)
                b -= lr * gb / (np.sqrt(Gb) + pa.ADA_EPS)
            else:
                W -= lr * gW
                b -= lr * gb
        yield W, b


def main():
    train_csv, traces_dir = sys.argv[1], sys.argv[2]
    val_csv = sys.argv[3] if len(sys.argv) > 3 else None

    pa = load_part_a()
    df = pd.read_csv(train_csv)
    feat = pa.get_feature_columns(df)
    assert len(feat) == 78, f"expected 78 feature columns, got {len(feat)}"
    X = df[feat].to_numpy(np.float64)
    y = df["label"].to_numpy(np.int64)

    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    X = (X - mu) / sd
    Y = pa.one_hot(y)

    all_ok = True
    for method in ("full_batch", "mini_batch", "sgd", "adagrad"):
        errs = []
        for ep, (W, b) in enumerate(replay_first_epochs(pa, X, Y, method), 1):
            ref = os.path.join(traces_dir, f"{method}_epoch{ep}.txt")
            Wr, br = load_snapshot(ref)
            errs.append(max(np.abs(W - Wr).max(), np.abs(b - br).max()))
        ok = max(errs) < TOL
        all_ok &= ok
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {method:10s} max|diff| epochs 1-5: "
              + "  ".join(f"{e:.2e}" for e in errs))

    if val_csv:
        try:
            from sklearn.metrics import average_precision_score
        except ImportError:
            print("(scikit-learn not installed; skipping Macro-AP check)")
            return
        va = pd.read_csv(val_csv)
        Xv = (va[feat].to_numpy(np.float64) - mu) / sd
        Yv = np.eye(3)[va["label"].to_numpy(np.int64)]
        for method in ("full_batch", "mini_batch", "sgd", "adagrad"):
            W, b = pa.train(X, y, method)
            Pv = pa.softmax(Xv @ W + b)
            ap = average_precision_score(Yv, Pv, average="macro")
            print(f"{method:10s} val Macro-AP = {ap:.4f}")

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
