"""
Generate every Part (c) report asset from the real dataset.

Usage (with your final part_c.py in the same folder):
    python3 make_report_partc.py partc_data_updated/ report_assets/

Writes into report_assets/:
    fig_c_threshold.png   M vs threshold on val.csv, chosen threshold marked
    fig_c_eps.png         best achievable M and best threshold vs 1/eps
    partc_report.json     all numbers (top-10 features, imbalance table,
                          final metrics table)
and prints a human-readable summary.

Then run:  python3 build_report.py report_assets/   -> report.pdf
"""

import importlib.util
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

spec = importlib.util.spec_from_file_location("partc", "part_c.py")
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)

BASELINE_78 = None  # auto-detected: the 78 columns shared with part_ab files


def val_metrics(y, scores, t):
    s = pc.score(y, (scores >= t).astype(int))
    s["threshold"] = float(t)
    return s


def main():
    dataset_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    train = pd.read_csv(os.path.join(dataset_dir, "train.csv"))
    val = pd.read_csv(os.path.join(dataset_dir, "val.csv"))
    given_columns = pc.feature_columns(train)

    combo_lookup = pc.load_combo_features(
        dataset_dir, list(train["release_id"]) + list(val["release_id"]))

    raw_train = pc.build_feature_matrix(train, train["release_id"],
                                        given_columns, combo_lookup)
    raw_val = pc.build_feature_matrix(val, val["release_id"],
                                      given_columns, combo_lookup)
    prep = pc.fit_preprocessing(raw_train)
    X_train = pc.apply_preprocessing(raw_train, prep)
    X_val = pc.apply_preprocessing(raw_val, prep)
    y_train = train["label"].to_numpy(np.int64)
    y_val = val["label"].to_numpy(np.int64)
    patients_train = train["patient"].to_numpy()

    # ---- reproduce the pipeline's selection (train-only model for val) ----
    print("reproducing pipeline selection:")
    reg_c, oof, fold_index, val_scores, threshold = pc.select_regularisation(
        X_train, y_train, patients_train, X_val, y_val)
    print(f"C={reg_c:g}, threshold={threshold:.6f}")

    results = {"C": reg_c, "threshold": float(threshold)}

    # ---- (i) top-10 features of the FINAL model (train+val) ----
    X_lab = np.vstack([X_train, X_val])
    y_lab = np.concatenate([y_train, y_val])
    final = pc.fit_model(X_lab, y_lab, reg_c)
    all_names = list(given_columns)
    if combo_lookup is not None:
        all_names += list(pc.COMBO_FEATURE_NAMES)
    kept_names = [n for n, k in zip(all_names, prep["informative"]) if k]
    w = final.coef_.ravel()
    order = np.argsort(-np.abs(w))[:10]
    results["nnz"] = int((w != 0).sum())
    results["d"] = int(len(w))
    results["top10"] = [
        {"name": kept_names[j],
         "modality": ("raw-signal engineered" if kept_names[j].startswith("cb_")
                      else "given feature"),
         "coef": round(float(w[j]), 4)}
        for j in order]
    print(f"final model: {results['nnz']} nonzero of {results['d']} features")

    # ---- (ii) class imbalance: cost-weighted vs unweighted, on val ----
    imb = {}
    for tag, cw in (("weighted", pc.class_weights(y_train)),
                    ("unweighted", None)):
        m = LogisticRegression(C=reg_c, class_weight=cw, penalty="l1",
                               solver="liblinear", max_iter=5000,
                               random_state=pc.SEED)
        m.fit(X_train, y_train)
        sc = m.predict_proba(X_val)[:, 1]
        # weighted variant uses the pipeline's threshold; the unweighted
        # comparison gets its own threshold by the same rule on val
        t_v = threshold if tag == "weighted" else pc.choose_threshold(y_val, sc)
        row = val_metrics(y_val, sc, t_v)
        row["AP"] = float(average_precision_score(y_val, sc))
        imb[tag] = row
        print(f"imbalance[{tag}]: M={row['M']:+.4f} tpr={row['tpr']:.3f} "
              f"fpr={row['fpr']:.5f} TP={row['tp']} FP={row['fp']} "
              f"AP={row['AP']:.4f} @ t={row['threshold']:.4f}")
    results["imbalance"] = imb

    # ---- (iii) figures ----
    # M vs threshold on val
    cand = np.unique(val_scores[y_val == 1])
    P = max(int((y_val == 1).sum()), 1)
    N = max(int((y_val == 0).sum()), 1)
    tp = pc.counts_at_or_above(val_scores[y_val == 1], cand)
    fp = pc.counts_at_or_above(val_scores[y_val == 0], cand)
    m_curve = tp / P - pc.FALSE_POSITIVE_PENALTY * fp / N
    fig, ax = plt.subplots(figsize=(6.2, 3.2), dpi=200)
    ax.plot(cand, m_curve, lw=1.2)
    ax.axvline(threshold, color="tab:red", ls="--", lw=1.2,
               label=f"chosen threshold = {threshold:.4f}")
    ax.set_xlabel("decision threshold on p(AF)")
    ax.set_ylabel("M = TPR - FPR/eps  (eps = 0.01)")
    ax.set_title("M vs threshold on val.csv")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_c_threshold.png"))
    plt.close(fig)
    k = int(np.argmin(np.abs(cand - threshold)))
    results["val_M_at_threshold"] = float(m_curve[k])
    results["val_best_M"] = float(m_curve.max())

    # eps sweep: 1/eps uniform over [10, 1000]
    inv_eps = np.linspace(10, 1000, 100)
    best_m, best_t = [], []
    for pen in inv_eps:
        m_pen = tp / P - pen * fp / N
        j = int(np.argmax(m_pen))
        best_m.append(float(m_pen[j]))
        best_t.append(float(cand[j]))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.2, 4.4), dpi=200,
                                 sharex=True)
    a1.plot(inv_eps, best_m, lw=1.2)
    a1.set_ylabel("best achievable M")
    a1.grid(alpha=0.3)
    a1.set_title("Effect of the false-positive penalty 1/eps (val.csv)")
    a2.plot(inv_eps, best_t, lw=1.2, color="tab:orange")
    a2.axhline(threshold, color="tab:red", ls="--", lw=1)
    a2.set_ylabel("threshold achieving it")
    a2.set_xlabel("1/eps")
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_c_eps.png"))
    plt.close(fig)
    results["eps_sweep"] = {"inv_eps": [10, 1000],
                            "best_m_ends": [best_m[0], best_m[-1]],
                            "best_t_ends": [best_t[0], best_t[-1]]}

    # ---- (iv) final metrics table on val ----
    table = {"final @ chosen t": val_metrics(y_val, val_scores, threshold),
             "final @ 0.5": val_metrics(y_val, val_scores, 0.5)}
    # Part (a)-style baseline: plain (unweighted, L2) LR on the 78 baseline
    # feature columns only, threshold 0.5
    ab_cols = [c for c in given_columns if not c.startswith("cb_")][:78]
    prep_b = pc.fit_preprocessing(pc.to_float_matrix(train, ab_cols))
    Xb_tr = pc.apply_preprocessing(pc.to_float_matrix(train, ab_cols), prep_b)
    Xb_va = pc.apply_preprocessing(pc.to_float_matrix(val, ab_cols), prep_b)
    base = LogisticRegression(max_iter=5000, random_state=pc.SEED)
    base.fit(Xb_tr, y_train)
    base_scores = base.predict_proba(Xb_va)[:, 1]
    table["part(a) baseline @ 0.5"] = val_metrics(y_val, base_scores, 0.5)
    results["final_table"] = table
    for name, row in table.items():
        print(f"{name:24s} M={row['M']:+.4f} TP={row['tp']} FP={row['fp']} "
              f"recall={row['tpr']:.3f} fpr={row['fpr']:.5f}")

    with open(os.path.join(out_dir, "partc_report.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"\nassets written to {out_dir}/ "
          "(fig_c_threshold.png, fig_c_eps.png, partc_report.json)")


if __name__ == "__main__":
    main()
