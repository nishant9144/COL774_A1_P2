"""
Build report.pdf (<= 4 pages) for COL 774 Assignment 1, Part 2.

Usage:
    python3 build_report.py report_assets/

Expects in the current folder:  fig_a_train.png, fig_a_val.png,
parta_stats.json (provided). Expects in report_assets/:
fig_c_threshold.png, fig_c_eps.png, partc_report.json
(produced by make_report_partc.py). Edit NAMES below before building.
"""

import json
import os
import sys

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

NAMES = "<YOUR NAME(S) AND ENTRY NUMBER(S) HERE>"

assets = sys.argv[1] if len(sys.argv) > 1 else "report_assets"
pa = json.load(open("parta_stats.json"))
pcr = json.load(open(os.path.join(assets, "partc_report.json")))

styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=13,
                    spaceBefore=8, spaceAfter=4)
H2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11,
                    spaceBefore=6, spaceAfter=3)
BODY = ParagraphStyle("B", parent=styles["Normal"], fontSize=9.2, leading=11.6)
SMALL = ParagraphStyle("S", parent=styles["Normal"], fontSize=8, leading=10)

doc = SimpleDocTemplate("report.pdf", pagesize=A4,
                        leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                        topMargin=1.3 * cm, bottomMargin=1.3 * cm)
S = []


def para(txt, style=BODY):
    S.append(Paragraph(txt, style))


def table(rows, widths=None, fontsize=8):
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), fontsize),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.92, 0.92, 0.95)),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
    ]))
    S.append(t)


para("COL 774 - Assignment 1, Part 2: Logistic Regression - Report",
     styles["Title"])
para(NAMES, BODY)

# ------------------------------------------------------------- Part (a)
para("Part (a): Gradient-descent variants", H1)
para("All four optimisers were implemented from scratch exactly as "
     "prescribed (zero initialisation, float64, stabilised softmax with "
     "logit clipping to [-60, 0], per-batch gradient normalisation, seed "
     "774, shuffling via numpy.random.default_rng(774) with one "
     "permutation per epoch). Weight trajectories match the released "
     "reference snapshots for the first five epochs of every method to "
     "within 5x10<super>-10</super>, and the per-epoch training losses "
     "match the released loss_by_epoch.csv to 10<super>-15</super>. The "
     "figures below plot mean cross-entropy against cumulative training "
     "time (log scale); loss-evaluation time is excluded from the clock.")
S.append(Spacer(1, 4))
S.append(Image("fig_a_train.png", width=15.5 * cm, height=8.2 * cm * 3.4/6.4))
S.append(Image("fig_a_val.png", width=15.5 * cm, height=8.2 * cm * 3.4/6.4))
S.append(Spacer(1, 4))

rows = [["method", "epochs", "total time (s)", "final train loss",
         "final val loss", "min val loss", "min-val epoch"]]
order = [("full_batch", "Full-batch GD"), ("mini_batch", "Mini-batch GD"),
         ("sgd", "SGD"), ("adagrad", "Mini-batch AdaGrad")]
for key, label in order:
    p = pa[key]
    rows.append([label, f"{p['epochs']}", f"{p['total_time']:.2f}",
                 f"{p['final_train']:.4f}", f"{p['final_val']:.4f}",
                 f"{p['min_val']:.4f}", f"{p['min_val_epoch']}"])
table(rows)
S.append(Spacer(1, 4))
para("<b>Which method reduces the loss fastest?</b> Mini-batch AdaGrad, at "
     "every time budget: at t = 0.1 s its training loss is 0.489 versus "
     "0.506 (mini-batch GD) and 0.538 (full-batch GD); at t = 0.3 s it "
     "reaches 0.475 versus 0.479 and 0.501. The adaptive per-parameter "
     "step lets it take large early steps on rarely-active features. "
     "Plain SGD is the slowest in wall-clock time because one-example "
     "updates cannot use vectorised matrix products (3.5 s for only 30 "
     "epochs) and its small prescribed learning rate (0.001) makes "
     "progress per update tiny.")
para("<b>When does each model start to overfit?</b> Mini-batch GD reaches "
     "its minimum validation loss (0.5281) at epoch 72 (t = 0.47 s) and "
     "the validation loss then drifts upward to 0.5301 while training "
     "loss keeps falling - mild overfitting from roughly epoch 72 "
     "onward. Mini-batch AdaGrad reaches its minimum (0.5265) at epoch "
     "193 of 200; only a marginal rise follows, so it barely begins to "
     "overfit at the very end of its budget. Full-batch GD (500 epochs) "
     "and SGD (30 epochs) never overfit within their prescribed budgets: "
     "their validation loss is still decreasing at the final epoch, i.e. "
     "both are stopped while still underfitting.")

# ------------------------------------------------------------- Part (c)
para("Part (c): Feature engineering for AF detection", H1)

para("(i) Features and preprocessing", H2)
para("We use all 392 given feature columns (78 baseline + 314 Goodfellow "
     "et al.) plus 8 features engineered from the raw 30 s / 250 Hz ECG "
     "with NumPy/SciPy only. The engineered family is beat-detection-"
     "free: the signal is band-passed (QRS band 5-15 Hz), rectified and "
     "smoothed into an amplitude envelope, and rhythm regularity is read "
     "from the envelope's autocorrelation - a strong, sharp "
     "autocorrelation peak in the physiological lag range (30-240 bpm) "
     "indicates a periodic rhythm, whereas atrial fibrillation "
     "('irregularly irregular') flattens it. Features: envelope "
     "autocorrelation peak height, its lag in bpm, the strongest "
     "secondary peak, autocorrelation at a fixed 50 bpm lag, envelope "
     "p90/p10 dynamic ratio, respiratory-band (0.15-0.4 Hz) modulation "
     "fraction, low/high-band (1-8 Hz vs 8-20 Hz) envelope correlation, "
     "and a detrended-signal energy fraction. Preprocessing (all fitted "
     "on train.csv only, applied unchanged to val/test): non-finite "
     "values to NaN, per-column median imputation, standardisation, "
     "clipping to +/-10 standard deviations, and removal of "
     "near-constant columns. The final classifier is L1-regularised "
     "binary logistic regression (liblinear); C is chosen from "
     "{1e-2, 1e-3, 1e-4} by patient-grouped 5-fold cross-validation "
     "(never splitting one patient across folds), scoring the "
     "competition metric M on pooled out-of-fold + validation "
     "predictions. Chosen C = %s; the L1 penalty performs implicit "
     "feature selection, keeping %s of %s features." %
     (f"{pcr['C']:g}", pcr["nnz"], pcr["d"]))
para("<b>Top 10 features</b> (ranked by absolute standardised regression "
     "coefficient of the final model; all inputs are standardised, so "
     "|coefficient| is directly comparable):", BODY)
rows = [["#", "feature", "modality", "|std. coef|"]]
for i, f in enumerate(pcr["top10"], 1):
    rows.append([str(i), f["name"], f["modality"], f"{abs(f['coef']):.4f}"])
table(rows, widths=[0.8 * cm, 7.5 * cm, 4.5 * cm, 2.5 * cm])

para("(ii) Class imbalance", H2)
w, u = pcr["imbalance"]["weighted"], pcr["imbalance"]["unweighted"]
para("AF is the minority class and the metric M = TPR - FPR/eps "
     "(eps = 0.01) punishes false positives roughly 100x more than it "
     "rewards recall. We therefore encode the metric's own cost ratio "
     "into the loss: class weights {0: 100 P/N, 1: 1}, where P and N "
     "are the training AF / non-AF counts, so that one false positive "
     "costs the loss as much as the M-equivalent number of missed AF "
     "windows. Compared with the unweighted model (same features, same "
     "C, its own threshold chosen by the same rule):", BODY)
rows = [["model", "M", "TP", "FP", "recall", "FPR", "Avg. Precision"],
        ["cost-weighted (ours)", f"{w['M']:+.4f}", str(w['tp']),
         str(w['fp']), f"{w['tpr']:.3f}", f"{w['fpr']:.5f}",
         f"{w['AP']:.4f}"],
        ["unweighted", f"{u['M']:+.4f}", str(u['tp']), str(u['fp']),
         f"{u['tpr']:.3f}", f"{u['fpr']:.5f}", f"{u['AP']:.4f}"]]
table(rows)
para("M, FP and FPR respond most directly to the reweighting, because the "
     "weighting shifts the decision boundary toward high precision; "
     "Average Precision moves much less, since AP measures the ranking "
     "of scores, which reweighting changes only mildly. This is why AP "
     "alone would understate the benefit of imbalance handling for this "
     "metric, while M/FP/FPR reveal it.", BODY)

para("(iii) Threshold selection", H2)
para("The probability threshold is treated as a model parameter. We pool "
     "patient-grouped out-of-fold predictions on train.csv with direct "
     "predictions on val.csv (both from models that never saw the "
     "scored patients) and choose the threshold maximising pooled M, "
     "subject to a recall floor of 0.70 (the task disqualifies "
     "TPR < 0.1; the floor also guards against degenerate all-negative "
     "solutions). Chosen threshold: %.4f. The first figure shows M "
     "versus threshold on val.csv with the chosen value marked. The "
     "second figure sweeps the penalty 1/eps uniformly over [10, 1000]: "
     "as 1/eps grows, each false positive becomes more expensive, so "
     "the best-achievable M decreases monotonically and the threshold "
     "achieving it increases toward the top of the score distribution - "
     "the optimal operating point retreats to ever-smaller, "
     "higher-precision subsets of confident AF predictions. For small "
     "1/eps the optimum is a low threshold with high recall; near "
     "1/eps = 1000 only near-certain predictions remain worth making." %
     pcr["threshold"])
S.append(Image(os.path.join(assets, "fig_c_threshold.png"),
               width=13.5 * cm, height=13.5 * cm * 3.2 / 6.2))
S.append(Image(os.path.join(assets, "fig_c_eps.png"),
               width=13.5 * cm, height=13.5 * cm * 4.4 / 6.2))

para("(iv) Final metrics of the submitted model (val.csv)", H2)
rows = [["model / operating point", "M", "TP", "FP", "AF recall", "AF FPR"]]
for name in ("final @ chosen t", "final @ 0.5", "part(a) baseline @ 0.5"):
    r = pcr["final_table"][name]
    rows.append([name, f"{r['M']:+.4f}", str(r['tp']), str(r['fp']),
                 f"{r['tpr']:.3f}", f"{r['fpr']:.5f}"])
table(rows)
para("The part (a) baseline is plain (unweighted, L2) logistic regression "
     "on only the 78 baseline features at threshold 0.5, i.e. the part "
     "(a) recipe applied to this binary task.", SMALL)

para("Disclosure", H2)
para("AI assistance (Anthropic's Claude) was used throughout Part 2 for "
     "code development, debugging, verification against the released "
     "reference weight snapshots, and feature-engineering ideas; all "
     "submitted code was reviewed and is understood by us. Open-source "
     "libraries used: NumPy, pandas, SciPy, scikit-learn, matplotlib. "
     "Feature ideas for Part (c) draw on the PhysioNet/CinC 2017 "
     "literature: Christov & Krasteva (HRV + atrial-activity features "
     "with a linear classifier), Datta et al. (challenge winners; "
     "rhythm-feature pool and noise handling), and Sarkar et al. "
     "(Lorenz-plot rhythm measures); the 314 given columns come from "
     "the published Goodfellow et al. feature extractor.", SMALL)

doc.build(S)
print("wrote report.pdf")
