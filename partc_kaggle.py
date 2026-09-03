#!/usr/bin/env python3
"""Generates a Kaggle submission CSV from a trained model.pkl and a final_features.csv 

Usage:
    python3 partc_kaggle.py <model.pkl> <final_features.csv> <kaggle_submission.csv>

model.pkl is expected to hold weights/bias/threshold (see evaluate_partc.py). 

Output columns: Id (release_id), Prediction (0/1).
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    model_path, features_csv, out_csv = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    feat_df = pd.read_csv(features_csv)

    feature_cols = [c for c in feat_df.columns if c != 'release_id']
    X = feat_df[feature_cols].to_numpy(float)
    weights = np.asarray(model['weights'])
    if X.shape[1] != len(weights):
        print(f'ERROR: {features_csv.name} has {X.shape[1]} feature columns but model.pkl weights '
             f'has {len(weights)} : these must match exactly', file=sys.stderr)
        sys.exit(1)

    missing = feat_df[feature_cols].isna().all(axis=1)
    if missing.any():
        print(f'WARNING: {missing.sum()} row(s) in {features_csv.name} have no usable feature '
             f'values', file=sys.stderr)

    z = X @ weights + model['bias']
    p_af = 1.0 / (1.0 + np.exp(-z))
    prediction = (p_af >= model['threshold']).astype(int)

    submission = pd.DataFrame({'Id': feat_df['release_id'], 'Prediction': prediction})
    submission.to_csv(out_csv, index=False)
    print(f'wrote {out_csv}  ({len(submission)} rows, {prediction.sum()} predicted positive)')


if __name__ == '__main__':
    main()
