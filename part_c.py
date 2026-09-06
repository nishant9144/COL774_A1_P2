import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy import signal as sps
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

SEED = 774
FALSE_POSITIVE_PENALTY = 100.0
REGULARISATION_GRID = (1e-2,1e-3, 1e-4)
N_FOLDS = 5
RECALL_FLOORS = (0.70, 0.60, 0.50, 0.40, 0.30)
MINIMUM_THRESHOLD = 0.25
METADATA_COLUMNS = {"release_id", "patient", "label"}
CONSTANT_TOLERANCE = 1e-6
STANDARD_CLIP = 10.0
SAMPLING_RATE = 250.0

COMBO_FEATURE_NAMES = [
    "cb_env_p90_p10", "cb_env_resp_frac",
    "cb_env_ac_peak", "cb_env_ac_lag_bpm", "cb_env_ac_2nd",
    "cb_band_corr", "cb_dos_frac", "cb_env_ac_50",
]

def bandpass(x, low_hz, high_hz):
    nyquist = SAMPLING_RATE / 2
    b, a = sps.butter(3, [low_hz / nyquist, high_hz / nyquist], btype="band")
    return sps.filtfilt(b, a, x)

def moving_average(x, width):
    cumulative = np.cumsum(np.concatenate([[0.0], x]))
    length = len(x)
    low = np.clip(np.arange(length) - width // 2, 0, length)
    high = np.clip(np.arange(length) - width // 2 + width, 0, length)
    return (cumulative[high] - cumulative[low]) / np.maximum(high - low, 1)

def correlation(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float(a @ b / (np.sqrt((a @ a) * (b @ b)) + 1e-12))

def extract_combo_features(x):
    features = {name: np.nan for name in COMBO_FEATURE_NAMES}
    try:
        x = np.asarray(x, float)
        x = x - np.median(x)
        power = float(x @ x) + 1e-12
        low_band = bandpass(x, 1.0, 8.0)
        high_band = bandpass(x, 8.0, 20.0)
        qrs_band = bandpass(x, 5.0, 15.0)

        features["cb_band_corr"] = correlation(np.abs(low_band),
                                               np.abs(high_band))

        detrended = moving_average(x, 4) - moving_average(x, int(0.43 * SAMPLING_RATE))
        features["cb_dos_frac"] = float(detrended @ detrended) / power

        envelope = moving_average(np.abs(qrs_band), int(0.12 * SAMPLING_RATE))
        p10, p90 = np.percentile(envelope, [10, 90])
        features["cb_env_p90_p10"] = float(p90 / (p10 + 1e-12))

        centred = envelope - envelope.mean()
        variance = float(centred @ centred) + 1e-12
        low_lag = int(60 * SAMPLING_RATE / 240)
        high_lag = int(60 * SAMPLING_RATE / 30)
        lags = np.arange(low_lag, min(high_lag, len(centred) - 1))
        autocorrelation = np.array([
            float(centred[:len(centred) - lag] @ centred[lag:]) / variance
            for lag in lags])
        peak = int(np.argmax(autocorrelation))
        features["cb_env_ac_peak"] = float(autocorrelation[peak])
        features["cb_env_ac_lag_bpm"] = float(60 * SAMPLING_RATE / lags[peak])
        far = np.abs(lags - lags[peak]) > int(0.15 * SAMPLING_RATE)
        features["cb_env_ac_2nd"] = (float(autocorrelation[far].max())
                                     if far.any() else np.nan)
        lag_50 = int(round(60 * SAMPLING_RATE / 50))
        if low_lag <= lag_50 < lags[-1]:
            features["cb_env_ac_50"] = float(autocorrelation[lag_50 - low_lag])

        frequencies, spectrum = sps.welch(centred, fs=SAMPLING_RATE,
                                          nperseg=min(1024, len(centred)))
        respiratory = (frequencies >= 0.15) & (frequencies <= 0.4)
        features["cb_env_resp_frac"] = float(
            spectrum[respiratory].sum() / (spectrum.sum() + 1e-12))
    except Exception:
        pass
    return features

def load_combo_features(dataset_dir, needed_ids):
    signals_dir = os.path.join(dataset_dir, "raw_signals")
    if not os.path.isdir(signals_dir):
        print("  raw_signals/ not found - using the given features only")
        return None

    wanted = set(needed_ids)
    extracted = {}
    try:
        files = sorted(f for f in os.listdir(signals_dir) if f.endswith(".npz"))
        for position, filename in enumerate(files, start=1):
            with np.load(os.path.join(signals_dir, filename)) as archive:
                ids, signals = archive["release_id"], archive["signal"]
                for row, release_id in enumerate(ids):
                    if release_id in wanted:
                        extracted[release_id] = extract_combo_features(signals[row])
            if position % 10 == 0 or position == len(files):
                print(f"  raw signals {position}/{len(files)}, "
                      f"{len(extracted)} windows", flush=True)
    except Exception as error:
        print(f"  raw extraction failed ({error}) - continuing without it")
        return None
    return extracted

def build_feature_matrix(df, release_ids, given_columns, combo_lookup):
    given = to_float_matrix(df, given_columns)
    if combo_lookup is None:
        return given
    absent = {name: np.nan for name in COMBO_FEATURE_NAMES}
    rows = pd.DataFrame([combo_lookup.get(rid, absent) for rid in release_ids],
                        columns=COMBO_FEATURE_NAMES)
    combo = np.array(rows.to_numpy(float), copy=True)
    combo[~np.isfinite(combo)] = np.nan
    return np.hstack([given, combo])

def feature_columns(df):
    return [c for c in df.columns if c.strip() not in METADATA_COLUMNS]

def to_float_matrix(df, columns):
    matrix = df[columns].to_numpy(float)
    matrix[~np.isfinite(matrix)] = np.nan
    return matrix

def fit_preprocessing(X_train):
    medians = np.nan_to_num(np.nanmedian(X_train, axis=0))
    imputed = np.where(np.isnan(X_train), medians, X_train)
    spread = imputed.std(axis=0)
    return {
        "medians": medians,
        "centre": imputed.mean(axis=0),
        "scale": np.where(spread <= CONSTANT_TOLERANCE, 1.0, spread),
        "informative": spread > CONSTANT_TOLERANCE,
    }

def apply_preprocessing(X, prep):
    imputed = np.where(np.isnan(X), prep["medians"], X)
    standardised = (imputed - prep["centre"]) / prep["scale"]
    standardised = np.clip(standardised, -STANDARD_CLIP, STANDARD_CLIP)
    return standardised[:, prep["informative"]]

def score(y_true, y_pred):
    positives = max(int((y_true == 1).sum()), 1)
    negatives = max(int((y_true == 0).sum()), 1)
    true_positives = int(((y_pred == 1) & (y_true == 1)).sum())
    false_positives = int(((y_pred == 1) & (y_true == 0)).sum())

    tpr = true_positives / positives
    fpr = false_positives / negatives
    return {
        "M": tpr - FALSE_POSITIVE_PENALTY * fpr,
        "tpr": tpr,
        "fpr": fpr,
        "tp": true_positives,
        "fp": false_positives,
        "precision": true_positives / max(true_positives + false_positives, 1),
    }

def class_weights(y):
    positives = int((y == 1).sum())
    negatives = int((y == 0).sum())
    ratio = FALSE_POSITIVE_PENALTY * (positives + 10) / (negatives + 50)
    return {0: ratio, 1: 1.0}

def fit_model(X, y, regularisation_c):
    model = LogisticRegression(C=regularisation_c, class_weight=class_weights(y),
                               penalty="l1", solver="liblinear", max_iter=5000,
                               random_state=SEED)
    model.fit(X, y)
    return model

def counts_at_or_above(scores, candidates):
    ordered = np.sort(scores)
    return len(ordered) - np.searchsorted(ordered, candidates, side="left")

def threshold_for_floor(y, out_of_fold, recall_floor):
    candidates = np.unique(out_of_fold[y == 1])
    positives = max(int((y == 1).sum()), 1)
    negatives = max(int((y == 0).sum()), 1)
    true_positives = counts_at_or_above(out_of_fold[y == 1], candidates)
    false_positives = counts_at_or_above(out_of_fold[y == 0], candidates)
    recall = true_positives / positives
    pooled_m = recall - FALSE_POSITIVE_PENALTY * false_positives / negatives
    allowed = recall >= recall_floor
    if not allowed.any():
        return None
    scores = pooled_m[allowed]
    best = np.flatnonzero(scores == scores.max())[0]
    return float(candidates[allowed][best])

def choose_threshold(y, out_of_fold):
    fallback = None
    for recall_floor in RECALL_FLOORS:
        threshold = threshold_for_floor(y, out_of_fold, recall_floor)
        if threshold is None:
            continue
        if fallback is None:
            fallback = threshold
        if threshold >= MINIMUM_THRESHOLD:
            print(f"  recall floor {recall_floor:.2f} -> threshold "
                  f"{threshold:.6f} (accepted)")
            return threshold
        print(f"  recall floor {recall_floor:.2f} -> threshold "
              f"{threshold:.6f} (below {MINIMUM_THRESHOLD}, relaxing)")
    print("  no floor reached the minimum threshold; using the most demanding")
    return fallback

def report_folds(y, predicted, fold_index):
    for k in range(N_FOLDS):
        fold = score(y[fold_index == k], predicted[fold_index == k])
        print(f"  fold {k}: M={fold['M']:+.4f} tpr={fold['tpr']:.3f} "
              f"fpr={fold['fpr']:.5f} TP={fold['tp']} FP={fold['fp']}")

    pooled = score(y, predicted)
    print(f"  pooled: M={pooled['M']:+.4f} tpr={pooled['tpr']:.3f} "
          f"fpr={pooled['fpr']:.5f} precision={pooled['precision']:.3f}")

def cross_validate(X, y, patients, regularisation_c):
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True,
                                    random_state=SEED)
    folds = list(splitter.split(X, y, patients))

    fold_index = np.empty(len(y), dtype=int)
    out_of_fold = np.zeros(len(y))
    for k, (train_rows, held_out) in enumerate(folds):
        fold_index[held_out] = k
        model = fit_model(X[train_rows], y[train_rows], regularisation_c)
        out_of_fold[held_out] = model.predict_proba(X[held_out])[:, 1]
    return out_of_fold, fold_index

def held_out_scores(X_train, y_train, patients_train, X_val, regularisation_c):
    out_of_fold, fold_index = cross_validate(X_train, y_train, patients_train,
                                             regularisation_c)
    model = fit_model(X_train, y_train, regularisation_c)
    val_scores = model.predict_proba(X_val)[:, 1]
    return out_of_fold, fold_index, val_scores

def select_regularisation(X_train, y_train, patients_train, X_val, y_val):
    combined_y = np.concatenate([y_train, y_val])
    best = None
    for regularisation_c in REGULARISATION_GRID:
        out_of_fold, fold_index, val_scores = held_out_scores(
            X_train, y_train, patients_train, X_val, regularisation_c)
        combined = np.concatenate([out_of_fold, val_scores])
        threshold = choose_threshold(combined_y, combined)
        pooled = score(combined_y, (combined >= threshold).astype(int))["M"]
        print(f"  C={regularisation_c:<8.0e} pooled M={pooled:+.4f}")
        if best is None or pooled > best[0]:
            best = (pooled, regularisation_c, out_of_fold, fold_index,
                    val_scores, threshold)
    return best[1:]

def report_split(name, y_true, scores, threshold):
    result = score(y_true, (scores >= threshold).astype(int))
    print(f"  {name}: M={result['M']:+.4f} tpr={result['tpr']:.3f} "
          f"fpr={result['fpr']:.5f} TP={result['tp']} FP={result['fp']} "
          f"precision={result['precision']:.3f}")

def save_model(path, model, threshold, regularisation_c):
    weights = model.coef_.ravel().astype(np.float64)
    with open(path, "wb") as handle:
        pickle.dump({
            "weights": weights,
            "bias": float(model.intercept_[0]),
            "threshold": float(threshold),
            "method": "logistic regression on given + combination features, "
                      f"C={regularisation_c:g}, adaptive recall floor",
        }, handle)

def save_features(path, X_test, release_ids):
    columns = [f"feat_{i}" for i in range(X_test.shape[1])]
    features = pd.DataFrame(X_test, columns=columns)
    features["release_id"] = release_ids
    features.to_csv(path, index=False)

def main():
    if len(sys.argv) != 4:
        print("usage: python3 part_c.py dataset_dir/ model.pkl "
              "final_features.csv")
        sys.exit(1)
    dataset_dir, model_path, features_path = sys.argv[1:4]

    train = pd.read_csv(os.path.join(dataset_dir, "train.csv"))
    val = pd.read_csv(os.path.join(dataset_dir, "val.csv"))
    test = pd.read_csv(os.path.join(dataset_dir, "test.csv"))
    given_columns = feature_columns(train)

    combo_lookup = load_combo_features(
        dataset_dir, list(train["release_id"]) + list(val["release_id"])
        + list(test["release_id"]))

    raw_train = build_feature_matrix(train, train["release_id"],
                                     given_columns, combo_lookup)
    raw_val = build_feature_matrix(val, val["release_id"],
                                   given_columns, combo_lookup)
    raw_test = build_feature_matrix(test, test["release_id"],
                                    given_columns, combo_lookup)

    prep = fit_preprocessing(raw_train)
    X_train = apply_preprocessing(raw_train, prep)
    X_val = apply_preprocessing(raw_val, prep)
    X_test = apply_preprocessing(raw_test, prep)

    y_train = train["label"].to_numpy(np.int64)
    y_val = val["label"].to_numpy(np.int64)
    patients_train = train["patient"].to_numpy()

    n_combo = len(COMBO_FEATURE_NAMES) if combo_lookup else 0
    n_features = X_train.shape[1]
    print(f"features: {n_features} ({n_features - n_combo} given + {n_combo} "
          f"combination) over {len(np.unique(patients_train))} training "
          f"patients + {len(np.unique(val['patient']))} validation patients")
    assert n_features < 500, f"feature dimension {n_features} must be < 500"

    print("selecting regularisation:")
    regularisation_c, out_of_fold, fold_index, val_scores, threshold = \
        select_regularisation(X_train, y_train, patients_train, X_val, y_val)
    print(f"chosen C = {regularisation_c:.0e}")
    print(f"threshold = {threshold:.6f}")

    report_folds(y_train, (out_of_fold >= threshold).astype(int), fold_index)
    report_split("val @ threshold", y_val, val_scores, threshold)
    report_split("val @ 0.5      ", y_val, val_scores, 0.5)

    X_labelled = np.vstack([X_train, X_val])
    y_labelled = np.concatenate([y_train, y_val])
    final_model = fit_model(X_labelled, y_labelled, regularisation_c)
    save_model(model_path, final_model, threshold, regularisation_c)
    save_features(features_path, X_test, test["release_id"].to_numpy())

    flagged = int((final_model.predict_proba(X_test)[:, 1] >= threshold).sum())
    print(f"test rows: {len(X_test)}, predicted positive: {flagged} "
          f"({flagged / len(X_test) * 100:.2f}%)")

if __name__ == "__main__":
    main()
