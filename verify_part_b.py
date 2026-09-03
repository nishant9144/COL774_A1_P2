"""
Verify part_b.py against the reference weight snapshots (epochs 1-5).

Usage:
    python3 verify_part_b.py part_ab_train.csv weight_traces/part_b/ [part_ab_val.csv]

Imports the gradient code and setup from part_b.py (so it tests YOUR actual
implementation), replays the first 5 epochs of baseline / classweight /
classweight2 / focal under the fixed mini-batch AdaGrad protocol, and reports
the max absolute difference vs the reference at every epoch. Below ~1e-8 is a
pass. If part_ab_val.csv is supplied and scikit-learn is installed, it also
reports validation Macro-AP and Balanced Accuracy for the fully trained
models (the two metrics the evaluator reports for this part).
"""

"""
python verify_part_b.py part_ab_train.csv weight_traces/part_b/ part_ab_val.csv
"""

import importlib.util
import os
import sys

import numpy as np
import pandas as pd

TOL = 1e-8


def load_part_b():
    spec = importlib.util.spec_from_file_location("part_b", "part_b.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_snapshot(path):
    M = np.loadtxt(path, delimiter=",")
    return M[1:], M[0]  # W, b


def method_setup(pb, method, y, n):
    alpha_k = pb.class_alphas(y)
    if method == "baseline":
        return np.ones(n), pb.weighted_ce_gradient
    if method == "classweight":
        return alpha_k[y], pb.weighted_ce_gradient
    if method == "classweight2":
        return alpha_k[y] ** 0.3, pb.weighted_ce_gradient
    if method == "focal":
        return alpha_k[y] ** 0.5, pb.focal_gradient
    raise ValueError(method)


def replay_first_epochs(pb, X, Y, per_ex, grad_fn, n_epochs=5):
    n, d = X.shape
    W = np.zeros((d, pb.NUM_CLASSES))
    b = np.zeros(pb.NUM_CLASSES)
    GW, Gb = np.zeros_like(W), np.zeros_like(b)
    rng = np.random.default_rng(pb.SEED)
    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, pb.BATCH_SIZE):
            idx = order[s:s + pb.BATCH_SIZE]
            gW, gb = grad_fn(X[idx], Y[idx], per_ex[idx], W, b)
            GW += gW * gW
            Gb += gb * gb
            W -= pb.LR * gW / (np.sqrt(GW) + pb.ADA_EPS)
            b -= pb.LR * gb / (np.sqrt(Gb) + pb.ADA_EPS)
        yield W, b


def main():
    train_csv, traces_dir = sys.argv[1], sys.argv[2]
    val_csv = sys.argv[3] if len(sys.argv) > 3 else None

    pb = load_part_b()
    df = pd.read_csv(train_csv)
    feat = pb.get_feature_columns(df)
    X = df[feat].to_numpy(np.float64)
    y = df["label"].to_numpy(np.int64)
    n = len(y)

    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    X = (X - mu) / sd
    Y = pb.one_hot(y)

    methods = ("baseline", "classweight", "classweight2", "focal")
    all_ok = True
    for method in methods:
        per_ex, grad_fn = method_setup(pb, method, y, n)
        errs = []
        for ep, (W, b) in enumerate(
                replay_first_epochs(pb, X, Y, per_ex, grad_fn), 1):
            Wr, br = load_snapshot(
                os.path.join(traces_dir, f"{method}_epoch{ep}.txt"))
            errs.append(max(np.abs(W - Wr).max(), np.abs(b - br).max()))
        ok = max(errs) < TOL
        all_ok &= ok
        print(f"[{'PASS' if ok else 'FAIL'}] {method:13s} "
              "max|diff| epochs 1-5: " + "  ".join(f"{e:.2e}" for e in errs))

    if val_csv:
        try:
            from sklearn.metrics import (average_precision_score,
                                         balanced_accuracy_score)
        except ImportError:
            print("(scikit-learn not installed; skipping metric check)")
            return
        va = pd.read_csv(val_csv)
        Xv = (va[feat].to_numpy(np.float64) - mu) / sd
        yv = va["label"].to_numpy(np.int64)
        Yv = np.eye(3)[yv]
        print(f"\n{'method':13s} {'Macro-AP':>9s} {'BalAcc':>7s} "
              f"{'Acc':>6s}  per-class recall (N, A, O)")
        for method in methods:
            W, b = pb.train(X, y, method)
            Pv = pb.softmax(Xv @ W + b)
            pred = Pv.argmax(1)
            ap = average_precision_score(Yv, Pv, average="macro")
            ba = balanced_accuracy_score(yv, pred)
            acc = (pred == yv).mean()
            rec = [((pred == k) & (yv == k)).sum() / (yv == k).sum()
                   for k in range(3)]
            print(f"{method:13s} {ap:9.4f} {ba:7.4f} {acc:6.4f}  "
                  f"({rec[0]:.3f}, {rec[1]:.3f}, {rec[2]:.3f})")

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
