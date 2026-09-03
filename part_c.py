"""
COL 774 - Assignment 1, Part 2(c): Binary AF detection with logistic regression.

Pipeline:
  1. Base features: the 392 provided columns (78 baseline + 314 Goodfellow).
     +/-inf -> NaN, median imputation, drop near-constant columns,
     standardise. All statistics fit on training rows only.
  2. Engineered block (fit on train only), motivated by CinC-2017 literature:
     AF = irregular RR AND absent P-waves; ectopy/noise = irregular RR with
     P-waves / poor detection quality. A linear model cannot express that
     conjunction, so we add explicit products:
       irregularity x {p-wave energy, QRS confidence, beat quality} and
       squares of the irregularity features.
  3. Train on train.csv + val.csv combined (48 patients; allowed by spec).
  4. Model + threshold selected by maximin patient-grouped OOF M
     (worst fold's M = TPR - 100*FPR, tie-break mean), pooled TPR >= 0.13.
  5. Prints per-fold results and per-patient FP report.

Usage:
    python3 part_c.py dataset_dir/ model.pkl final_features.csv
"""

import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

SEED = 774
EPS_PENALTY = 100.0
TPR_MARGIN = 0.13
N_FOLDS = 5
C_GRID = [0.001, 0.003, 0.01, 0.03]
WEIGHT_GRID = [None, "balanced"]
N_THRESH_CAND = 2000

META_COLS = {"release_id", "release id", "patient", "label"}

# CinC-2017-motivated interaction block (only columns that exist are used)
IRREGULARITY_COLS = ["rr_cv", "rr_rmssd_s", "rr_pnn50", "rr_pnn20",
                     "rr_sd1", "rr_sampen", "rr_cvsd", "delta_rr_mad_s"]
CONTEXT_COLS = ["beat_p_wave_energy", "qrs_detection_confidence",
                "valid_beat_fraction", "qrs_prominence_median"]


def get_feature_columns(df):
    return [c for c in df.columns if c.strip() not in META_COLS]


def clean(X):
    X = np.asarray(X, dtype=np.float64)
    X[~np.isfinite(X)] = np.nan
    return X


def fit_preprocessing(X_train, feat_names):
    medians = np.nanmedian(X_train, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    X = np.where(np.isnan(X_train), medians, X_train)
    stds = X.std(axis=0)
    keep = stds > 1e-12
    Xk = X[:, keep]
    kept_names = [n for n, k in zip(feat_names, keep) if k]
    means = Xk.mean(axis=0)
    scales = Xk.std(axis=0)
    scales[scales == 0.0] = 1.0
    Z = (Xk - means) / scales

    idx = {n: i for i, n in enumerate(kept_names)}
    pairs = [(idx[a], idx[b], f"{a}*{b}")
             for a in IRREGULARITY_COLS if a in idx
             for b in CONTEXT_COLS if b in idx]
    squares = [(idx[a], f"{a}^2") for a in IRREGULARITY_COLS if a in idx]

    E = engineered_block(Z, pairs, squares)
    e_means = E.mean(axis=0) if E.shape[1] else np.zeros(0)
    e_scales = E.std(axis=0) if E.shape[1] else np.zeros(0)
    e_scales[e_scales == 0.0] = 1.0

    names = (kept_names + [p[2] for p in pairs] + [s[1] for s in squares])
    return {"medians": medians, "keep": keep, "means": means,
            "scales": scales, "pairs": pairs, "squares": squares,
            "e_means": e_means, "e_scales": e_scales, "names": names}


def engineered_block(Z, pairs, squares):
    cols = [Z[:, i] * Z[:, j] for i, j, _ in pairs]
    cols += [Z[:, i] ** 2 for i, _ in squares]
    return (np.column_stack(cols) if cols
            else np.zeros((Z.shape[0], 0)))


def apply_preprocessing(X, st):
    X = np.where(np.isnan(X), st["medians"], X)
    Z = (X[:, st["keep"]] - st["means"]) / st["scales"]
    E = engineered_block(Z, st["pairs"], st["squares"])
    if E.shape[1]:
        E = (E - st["e_means"]) / st["e_scales"]
    return np.hstack([Z, E])


def stats(y_true, y_pred):
    P = max(int((y_true == 1).sum()), 1)
    N = max(int((y_true == 0).sum()), 1)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tpr, fpr = tp / P, fp / N
    return {"M": tpr - EPS_PENALTY * fpr, "tpr": tpr, "fpr": fpr,
            "tp": tp, "fp": fp, "prec": tp / max(tp + fp, 1)}


def fold_ms(y, p, fold_of, t):
    pred = (p >= t).astype(int)
    return [stats(y[fold_of == k], pred[fold_of == k])["M"]
            for k in range(N_FOLDS)]


def robust_threshold(y, p, fold_of, tpr_floor=TPR_MARGIN):
    pos = p[y == 1]
    cand = np.unique(np.quantile(pos, np.linspace(0.0, 1.0, N_THRESH_CAND)))
    best_t, best_key = None, (-np.inf, -np.inf)
    for t in cand:
        if stats(y, (p >= t).astype(int))["tpr"] < tpr_floor:
            continue
        ms = fold_ms(y, p, fold_of, t)
        key = (min(ms), float(np.mean(ms)))
        if key > best_key:
            best_key, best_t = key, float(t)
    if best_t is None:
        pos_sorted = np.sort(pos)[::-1]
        k = max(int(np.ceil(tpr_floor * len(pos_sorted))), 1)
        best_t = float(pos_sorted[k - 1])
    return best_t


def make_model(C, cw):
    return LogisticRegression(C=C, class_weight=cw, solver="lbfgs",
                              max_iter=2000, random_state=SEED)


def main():
    dataset_dir, model_path, features_path = sys.argv[1:4]

    train_df = pd.read_csv(os.path.join(dataset_dir, "train.csv"))
    val_df = pd.read_csv(os.path.join(dataset_dir, "val.csv"))
    test_df = pd.read_csv(os.path.join(dataset_dir, "test.csv"))

    feat_cols = get_feature_columns(train_df)
    rid_col = "release_id" if "release_id" in test_df.columns else "release id"

    full_df = pd.concat([train_df, val_df], ignore_index=True)
    X_raw = clean(full_df[feat_cols].to_numpy())
    y = full_df["label"].to_numpy(np.int64)
    groups = full_df["patient"].to_numpy()
    X_test_raw = clean(test_df[feat_cols].to_numpy())

    prep = fit_preprocessing(X_raw, feat_cols)
    X = apply_preprocessing(X_raw, prep)
    X_test = apply_preprocessing(X_test_raw, prep)
    d = X.shape[1]
    n_inter = len(prep["pairs"]) + len(prep["squares"])
    print(f"features: {d} total ({d - n_inter} base + {n_inter} engineered)")
    assert d < 500, f"feature dimension {d} must be < 500"

    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True,
                              random_state=SEED)
    folds = list(cv.split(X, y, groups))
    fold_of = np.empty(len(y), dtype=int)
    for k, (_, va_idx) in enumerate(folds):
        fold_of[va_idx] = k

    best = {"key": (-np.inf, -np.inf)}
    for C in C_GRID:
        for cw in WEIGHT_GRID:
            oof = np.zeros(len(y))
            for tr_idx, va_idx in folds:
                clf = make_model(C, cw)
                clf.fit(X[tr_idx], y[tr_idx])
                oof[va_idx] = clf.predict_proba(X[va_idx])[:, 1]
            t = robust_threshold(y, oof, fold_of)
            ms = fold_ms(y, oof, fold_of, t)
            sp = stats(y, (oof >= t).astype(int))
            key = (min(ms), float(np.mean(ms)))
            print(f"C={C:<6} cw={str(cw):<9} minM={min(ms):+.4f} "
                  f"meanM={np.mean(ms):+.4f} pooled M={sp['M']:+.4f} "
                  f"tpr={sp['tpr']:.3f} prec={sp['prec']:.3f}")
            if key > best["key"]:
                best = {"key": key, "C": C, "cw": cw, "oof": oof.copy(),
                        "t": t}

    threshold = best["t"]
    print(f"selected: C={best['C']} class_weight={best['cw']} "
          f"threshold={threshold:.6f}")

    pred = (best["oof"] >= threshold).astype(int)
    for k in range(N_FOLDS):
        s = stats(y[fold_of == k], pred[fold_of == k])
        print(f"  fold {k}: M={s['M']:+.4f} tpr={s['tpr']:.3f} "
              f"fpr={s['fpr']:.5f} TP={s['tp']} FP={s['fp']}")
    sp = stats(y, pred)
    print(f"pooled: M={sp['M']:+.4f} tpr={sp['tpr']:.3f} "
          f"fpr={sp['fpr']:.5f} prec={sp['prec']:.3f}")

    fp_mask = (pred == 1) & (y == 0)
    if fp_mask.any():
        rep = (pd.DataFrame({"patient": groups, "fp": fp_mask,
                             "nonaf": (y == 0)})
               .groupby("patient").sum().sort_values("fp", ascending=False))
        rep = rep[rep.fp > 0]
        print("FP by patient (patient, FP count / non-AF windows):")
        for pid, row in rep.head(10).iterrows():
            print(f"  {pid}: {int(row.fp)} / {int(row.nonaf)}")
    else:
        print("no OOF false positives at chosen threshold")

    clf = make_model(best["C"], best["cw"])
    clf.fit(X, y)
    weights = clf.coef_.ravel().astype(np.float64)
    bias = float(clf.intercept_[0])
    assert weights.shape[0] == d

    with open(model_path, "wb") as f:
        pickle.dump({"weights": weights, "bias": bias,
                     "threshold": float(threshold),
                     "method": f"LR C={best['C']} cw={best['cw']} "
                               f"train+val maximin +interactions"}, f)

    out = pd.DataFrame(X_test, columns=[f"feat_{j}" for j in range(d)])
    out["release_id"] = test_df[rid_col].to_numpy()
    out.to_csv(features_path, index=False)


if __name__ == "__main__":
    main()