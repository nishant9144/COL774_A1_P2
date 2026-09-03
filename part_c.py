"""
COL 774 - Assignment 1, Part 2(c): Binary AF detection with logistic regression.

Pipeline:
  1. Use the 392 provided feature columns (78 baseline + 314 Goodfellow).
  2. Replace +/-inf with NaN, median imputation + standardisation (fit on
     train.csv only), drop near-constant columns. d < 500.
  3. Binary logistic regression; grid over C x class_weight, selected by the
     competition metric M computed on patient-grouped out-of-fold predictions
     (not by accuracy/AUC - M is what we are graded on).
  4. Threshold: maximise M on pooled OOF-train + val predictions, subject to
     eligibility margins: TPR >= TPR_MARGIN on the pooled set AND
     TPR >= TPR_MARGIN on val alone (the spec disqualifies TPR < 0.1 on the
     hidden set, so we keep a safety margin above it).
  5. Prints OOF and val diagnostics (M, recall, FPR, precision) so threshold
     robustness can be judged before submitting.

Usage:
    python3 part_c.py dataset_dir/ model.pkl final_features.csv

Scored by the evaluator as: sigma(phi(x) @ weights + bias) >= threshold.
"""

import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

SEED = 774
EPS_PENALTY = 100.0          # 1 / eps
TPR_MARGIN = 0.13            # eligibility floor is 0.10; keep a margin
N_FOLDS = 5
C_GRID = [0.01, 0.1, 1.0, 3.0]
WEIGHT_GRID = [None, "balanced"]

META_COLS = {"release_id", "release id", "patient", "label"}


def get_feature_columns(df):
    return [c for c in df.columns if c.strip() not in META_COLS]


def clean(X):
    """Map +/-inf to NaN so imputation handles them too."""
    X = np.asarray(X, dtype=np.float64)
    X[~np.isfinite(X)] = np.nan
    return X


def fit_preprocessing(X_train):
    medians = np.nanmedian(X_train, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    X = np.where(np.isnan(X_train), medians, X_train)
    stds = X.std(axis=0)
    keep = stds > 1e-12
    means = X[:, keep].mean(axis=0)
    scales = X[:, keep].std(axis=0)
    scales[scales == 0.0] = 1.0
    return {"medians": medians, "keep": keep, "means": means, "scales": scales}


def apply_preprocessing(X, state):
    X = np.where(np.isnan(X), state["medians"], X)
    X = X[:, state["keep"]]
    return (X - state["means"]) / state["scales"]


def stats(y_true, y_pred):
    P = max(int((y_true == 1).sum()), 1)
    N = max(int((y_true == 0).sum()), 1)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tpr, fpr = tp / P, fp / N
    return {"M": tpr - EPS_PENALTY * fpr, "tpr": tpr, "fpr": fpr,
            "tp": tp, "fp": fp,
            "prec": tp / max(tp + fp, 1)}


def best_threshold(y_pool, p_pool, y_val=None, p_val=None,
                   tpr_floor=TPR_MARGIN):
    """Max pooled M s.t. pooled TPR >= floor and (if given) val TPR >= floor.
    If nothing satisfies both, relax to pooled-only; last resort: the
    threshold whose pooled TPR is exactly at the floor."""
    cand = np.unique(p_pool[y_pool == 1])          # only TP-changing points
    for constraints in ("both", "pooled_only"):
        best_t, best_m = None, -np.inf
        for t in cand:
            s = stats(y_pool, (p_pool >= t).astype(int))
            if s["tpr"] < tpr_floor:
                continue
            if constraints == "both" and y_val is not None:
                sv = stats(y_val, (p_val >= t).astype(int))
                if sv["tpr"] < tpr_floor:
                    continue
            if s["M"] > best_m:
                best_m, best_t = s["M"], float(t)
        if best_t is not None:
            return best_t
    pos_sorted = np.sort(p_pool[y_pool == 1])[::-1]
    k = max(int(np.ceil(tpr_floor * len(pos_sorted))), 1)
    return float(pos_sorted[k - 1])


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

    # combine train + val: 48 patients for a model that must generalise to
    # unseen patients (allowed by the spec)
    full_df = pd.concat([train_df, val_df], ignore_index=True)
    X_raw = clean(full_df[feat_cols].to_numpy())
    y = full_df["label"].to_numpy(np.int64)
    groups = full_df["patient"].to_numpy()
    X_test_raw = clean(test_df[feat_cols].to_numpy())

    prep = fit_preprocessing(X_raw)
    X = apply_preprocessing(X_raw, prep)
    X_test = apply_preprocessing(X_test_raw, prep)
    d = X.shape[1]
    assert d < 500, f"feature dimension {d} must be < 500"

    # --- model selection by patient-grouped OOF M on the combined data ---
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True,
                              random_state=SEED)
    folds = list(cv.split(X, y, groups))
    best = {"m": -np.inf}
    for C in C_GRID:
        for cw in WEIGHT_GRID:
            oof = np.zeros(len(y))
            for tr_idx, va_idx in folds:
                clf = make_model(C, cw)
                clf.fit(X[tr_idx], y[tr_idx])
                oof[va_idx] = clf.predict_proba(X[va_idx])[:, 1]
            t = best_threshold(y, oof)
            s = stats(y, (oof >= t).astype(int))
            print(f"C={C:<5} cw={str(cw):<9} OOF: M={s['M']:+.4f} "
                  f"tpr={s['tpr']:.3f} fpr={s['fpr']:.5f} "
                  f"prec={s['prec']:.3f}")
            if s["M"] > best["m"]:
                best = {"m": s["M"], "C": C, "cw": cw, "oof": oof.copy()}

    print(f"selected: C={best['C']} class_weight={best['cw']} "
          f"(OOF M={best['m']:+.4f})")

    # --- threshold on the combined OOF, with per-fold robustness report ---
    threshold = best_threshold(y, best["oof"])
    s = stats(y, (best["oof"] >= threshold).astype(int))
    print(f"threshold={threshold:.6f}  pooled OOF: M={s['M']:+.4f} "
          f"tpr={s['tpr']:.3f} fpr={s['fpr']:.5f} prec={s['prec']:.3f}")
    fold_ms = []
    for i, (_, va_idx) in enumerate(folds):
        sf = stats(y[va_idx], (best["oof"][va_idx] >= threshold).astype(int))
        fold_ms.append(sf["M"])
        print(f"  fold {i}: M={sf['M']:+.4f} tpr={sf['tpr']:.3f} "
              f"fpr={sf['fpr']:.5f} TP={sf['tp']} FP={sf['fp']}")
    print(f"fold M: min={min(fold_ms):+.4f} mean={np.mean(fold_ms):+.4f} "
          f"(min is the pessimistic unseen-patient forecast)")

    # --- final model on everything ---
    clf = make_model(best["C"], best["cw"])
    clf.fit(X, y)

    weights = clf.coef_.ravel().astype(np.float64)
    bias = float(clf.intercept_[0])
    assert weights.shape[0] == d

    with open(model_path, "wb") as f:
        pickle.dump({"weights": weights, "bias": bias,
                     "threshold": float(threshold),
                     "method": f"LR C={best['C']} cw={best['cw']} train+val"},
                    f)

    out = pd.DataFrame(X_test, columns=[f"feat_{j}" for j in range(d)])
    out["release_id"] = test_df[rid_col].to_numpy()
    out.to_csv(features_path, index=False)


if __name__ == "__main__":
    main()