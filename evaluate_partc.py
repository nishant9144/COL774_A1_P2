#!/usr/bin/env python3
"""
model.pkl is expected to hold atleast weights/bias/threshold. 

Usage:
    python3 evaluate_partc.py <test_csv_with_labels> <model.pkl> <final_features.csv>

model.pkl is expected to be a pickled dict with:
    weights    : array, shape (n_features,)  -- n_features must equal final_features.csv's feature
                                                 column count exactly
    bias       : float
    threshold  : float                       -- decision cutoff on P(AF)
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ALPHA = 100  


def score(y_true: np.ndarray, y_pred: np.ndarray, alpha: float = ALPHA) -> dict:
    P, N = int(y_true.sum()), int((y_true == 0).sum())
    tp = int((y_pred & (y_true == 1)).sum())
    fp = int((y_pred & (y_true == 0)).sum())
    return dict(M=tp / P - alpha * fp / N, recall=tp / P, fpr=fp / N, P=P, N=N, tp=tp, fp=fp)


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    test_csv, model_path, features_csv = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    true_labels = pd.read_csv(test_csv, usecols=['release_id', 'label']).set_index('release_id')
    feat_df = pd.read_csv(features_csv).set_index('release_id')
    feat_df = feat_df.reindex(true_labels.index)  # aligned by release_id

    missing = feat_df.isna().all(axis=1)
    if missing.any():
        print(f'WARNING: {missing.sum()} test release_ids from {test_csv.name} have no matching '
             f'row in {features_csv.name}', file=sys.stderr)

    X = feat_df.to_numpy(float)
    weights = np.asarray(model['weights'])
    if X.shape[1] != len(weights):
        print(f'ERROR: {features_csv.name} has {X.shape[1]} feature columns but model.pkl weights '
             f'has {len(weights)} : these must match exactly', file=sys.stderr)
        sys.exit(1)

    z = X @ weights + model['bias']
    p_af = 1.0 / (1.0 + np.exp(-z))
    y_pred = p_af >= model['threshold']
    y_true = true_labels['label'].to_numpy()

    r = score(y_true, y_pred)
    print(f"model: {model.get('method', '?')}   threshold: {model['threshold']:.6f}   epsilon: 1/{ALPHA}")
    print(f"P={r['P']}  N={r['N']}  TP={r['tp']}  FP={r['fp']}")
    print(f"recall={r['recall']:.4f}  fpr={r['fpr']:.4f}")
    print(f"M = {r['M']:.4f}")


if __name__ == '__main__':
    main()
