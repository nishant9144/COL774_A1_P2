"""
Diagnose why raw-signal features increase FPs on patients 51 / 45.

Usage:
    python3 diagnose_partc.py partc_data_updated/

Prints, for each raw feature:
  - mean over patient-51 non-AF windows, patient-45 non-AF windows
  - mean over true-AF windows (from the 2 most AF-rich patients)
  - mean over normal windows (from 2 low-AF patients)
Plus a QRS-detector validation: correlation and median |diff| between my
raw_nbeats and the instructors' n_qrs column, per patient.
Reuses the extractor from part_c.py.
"""

import importlib.util
import os
import sys

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("pc", "part_c.py")
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)


def npz_path(raw_dir, patient):
    for cand in (f"{patient}.npz", f"{int(patient):03d}.npz",
                 f"{str(patient).zfill(3)}.npz"):
        p = os.path.join(raw_dir, cand)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no npz for patient {patient!r} in {raw_dir}")


def patient_features(raw_dir, patient):
    """release_id -> raw feature row for one patient."""
    with np.load(npz_path(raw_dir, patient), allow_pickle=False) as d:
        rids = d["release_id"].astype(str)
        sig = d["signal"]
        return {rids[i]: pc.raw_window_features(sig[i])
                for i in range(len(rids))}


def group_mean(df, fmaps, mask):
    rows = [fmaps[p][r] for p, r in
            zip(df.loc[mask, "patient"].astype(str),
                df.loc[mask, "release_id"].astype(str))
            if p in fmaps and r in fmaps[p]]
    return np.nanmean(np.array(rows), axis=0) if rows else None


def main():
    dataset_dir = sys.argv[1]
    raw_dir = os.path.join(dataset_dir, "raw_signals")
    df = pd.concat([pd.read_csv(os.path.join(dataset_dir, "train.csv")),
                    pd.read_csv(os.path.join(dataset_dir, "val.csv"))],
                   ignore_index=True)
    df["patient"] = df["patient"].astype(str)

    suspects = [p for p in ("51", "051", "45", "045")
                if p in set(df["patient"])]
    af_counts = df.groupby("patient")["label"].agg(["sum", "count"])
    af_rich = list(af_counts.sort_values("sum", ascending=False)
                   .head(2).index)
    af_poor = list(af_counts.sort_values("sum").head(2).index)
    pats = list(dict.fromkeys(suspects + af_rich + af_poor))
    print(f"processing patients: {pats}", flush=True)

    fmaps = {}
    for p in pats:
        fmaps[p] = patient_features(raw_dir, p)
        print(f"  {p}: {len(fmaps[p])} windows done", flush=True)

    groups = {}
    for p in suspects:
        groups[f"pt{p} nonAF"] = (df["patient"] == p) & (df["label"] == 0)
        groups[f"pt{p} AF"] = (df["patient"] == p) & (df["label"] == 1)
    groups["true AF"] = df["patient"].isin(af_rich) & (df["label"] == 1)
    groups["normal"] = df["patient"].isin(af_poor) & (df["label"] == 0)

    means = {g: group_mean(df, fmaps, m) for g, m in groups.items()}
    hdr = "feature            " + "".join(f"{g:>14s}" for g in means
                                          if means[g] is not None)
    print("\n" + hdr)
    for i, name in enumerate(pc.RAW_NAMES):
        row = f"{name:19s}"
        for g, m in means.items():
            if m is not None:
                row += f"{m[i]:14.3f}"
        print(row)

    # QRS validation vs instructors' n_qrs
    if "n_qrs" not in df.columns:
        print("\n(n_qrs column not found; skipping QRS validation)")
        return
    print("\nQRS detector vs CSV n_qrs (per patient):")
    for p in pats:
        sub = df[df["patient"] == p]
        mine, theirs = [], []
        for r, nq in zip(sub["release_id"].astype(str), sub["n_qrs"]):
            if r in fmaps[p] and np.isfinite(fmaps[p][r][0]):
                mine.append(fmaps[p][r][0])
                theirs.append(nq)
        mine, theirs = np.array(mine), np.array(theirs, dtype=float)
        ok = np.isfinite(theirs)
        if ok.sum() > 5:
            c = np.corrcoef(mine[ok], theirs[ok])[0, 1]
            md = np.median(np.abs(mine[ok] - theirs[ok]))
            print(f"  pt {p}: corr={c:.3f}  median|diff|={md:.1f} beats  "
                  f"(n={ok.sum()})")


if __name__ == "__main__":
    main()
