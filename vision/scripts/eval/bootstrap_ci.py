"""Confidence intervals and paired comparisons over the cross-validation folds.

Collects every per-image prediction file of the cross-validation
(results/cv*/fold_k_<condition>.csv and results/cv_imagecls/fold_k_<method>.csv),
adds the majority-class baseline, and computes on the pooled held-out images:

  * accuracy, macro-F1, per-class recall, with 95% percentile intervals from a
    cluster bootstrap that resamples iNaturalist observations (not images)
    within each fold, so photographs of the same observation stay together;
  * mean ± SD across folds;
  * paired differences (same resampled observations for both conditions)
    against the original pipeline, against the majority baseline, and for the
    comparisons reported in the paper (PAPER_PAIRS), with a two-sided
    bootstrap p-value.

The majority baseline predicts, in each fold, the most frequent class of that
fold's training images (always "moulting" here).

Outputs (scripts/results/cv_stats/): metrics_ci.csv, paired_differences.csv, report.md

Usage (from vision/):
  python scripts/eval/bootstrap_ci.py --n_boot 5000
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

VISION_DIR = Path(__file__).resolve().parents[2]
RESULTS = VISION_DIR / "scripts" / "results"
OUT_DIR = RESULTS / "cv_stats"
CLASSES = ["moulting", "post-moult"]
REFERENCE = "pipeline"          # original detector-in-the-loop condition (yolo11n)
FINAL = "hybrid_full__rfdetr[hybrid]"   # final pipeline of the paper
# comparisons cited in the paper (A - B); pairs with a missing condition are skipped
PAPER_PAIRS = [
    ("rfdetr[detbench]", "yolo11n[detbench]"),          # best vs reference detector, geometric classifier
    ("oracle", "rfdetr[detbench]"),                     # annotated vs detected boxes, geometric classifier
    ("rfdetr[detbench]", "image_bioclip"),              # geometric pipeline vs whole-image probe
    (FINAL, "rfdetr[detbench]"),                        # hybrid vs geometry, same boxes
    (FINAL, "image_bioclip"),                           # hybrid vs whole-image probe
    (FINAL, "hybrid_full__rtdetr[hybrid]"),             # RF-DETR vs RT-DETR boxes, hybrid classifier
    ("hybrid_full__oracle[hybrid]", FINAL),             # annotated vs detected boxes, hybrid classifier
    ("hybrid_full__oracle[hybrid]", "oracle"),          # hybrid vs geometry, annotated boxes
    ("oracle", FINAL),                                  # geometric oracle vs final pipeline
]

ap = argparse.ArgumentParser()
ap.add_argument("--n_boot", type=int, default=5000)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()


def collect():
    frames = []
    for d in sorted(RESULTS.glob("cv*")):
        if not d.is_dir() or d.name == "cv_stats":
            continue
        tag = d.name[len("cv"):].lstrip("_")
        for f in sorted(d.glob("fold_*_*.csv")):
            m = re.match(r"fold_(\d+)_(.+)\.csv$", f.name)
            if not m:
                continue
            k, cond = int(m.group(1)), m.group(2)
            if tag and tag != "imagecls":
                cond = f"{cond}[{tag}]"
            elif tag == "imagecls":
                cond = f"image_{cond}"
            x = pd.read_csv(f)
            x["fold"], x["condition"] = k, cond
            frames.append(x[["fold", "condition", "filename", "true_stage", "pred_detector"]])
    df = pd.concat(frames, ignore_index=True)
    df["pred"] = df["pred_detector"].fillna("UNRESOLVED").astype(str)
    df["obs"] = df["filename"].str.split("_").str[0]
    return df.drop(columns="pred_detector")


def add_majority(df):
    ref = df[df["condition"] == REFERENCE]
    if ref.empty:
        ref = df.drop_duplicates(["fold", "filename"])
    feats = pd.read_csv(VISION_DIR / "data" / "annotated_features.csv")
    feats = feats[(feats["has_organism_box"] == 1) & (feats["has_exuviae_box"] == 1) & feats["stage"].isin(CLASSES)]
    rows = []
    for k, g in ref.groupby("fold"):
        split = pd.read_csv(VISION_DIR / "data" / "cv" / f"fold_{k}" / "split.csv")
        tr = feats.merge(split[split["split"] == "train"], on="observation_id")
        maj = tr["stage"].value_counts().idxmax()
        rows.append(g.assign(condition="majority_baseline", pred=maj))
    return pd.concat([df] + rows, ignore_index=True)


def score(y, p):
    acc = float(np.mean(y == p))
    f1s, rec = [], {}
    for c in CLASSES:
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
        rec[c] = rc
    return {"accuracy": acc, "macro_f1": float(np.mean(f1s)),
            "recall_moulting": rec["moulting"], "recall_post_moult": rec["post-moult"]}


def main():
    df = add_majority(collect())
    key = ["fold", "filename"]
    # keep only conditions that cover every held-out image (a method that failed on a fold is reported, not
    # silently allowed to shrink the comparison set for everybody)
    full = df.drop_duplicates(key).shape[0]
    cover = df.groupby("condition").apply(lambda g: g.drop_duplicates(key).shape[0])
    incomplete = cover[cover < full]
    for c, n in incomplete.items():
        print(f"skipping {c}: {n}/{full} images (incomplete folds)")
    df = df[~df["condition"].isin(incomplete.index)]
    conds = sorted(df["condition"].unique())
    counts = df.groupby(key)["condition"].nunique()
    common = counts[counts == len(conds)].index
    df = df.set_index(key).loc[common].reset_index()
    print(f"conditions: {conds}\nimages common to all conditions: {len(common)}")

    wide = df.pivot_table(index=key + ["obs", "true_stage"], columns="condition", values="pred", aggfunc="first").reset_index()
    y = wide["true_stage"].to_numpy()
    P = {c: wide[c].to_numpy() for c in conds}

    # cluster bootstrap: resample observations within each fold
    rng = np.random.default_rng(args.seed)
    groups = [np.flatnonzero((wide["fold"] == k).to_numpy() & (wide["obs"] == o).to_numpy())
              for k in sorted(wide["fold"].unique()) for o in wide.loc[wide["fold"] == k, "obs"].unique()]
    fold_of_group = np.array([wide.loc[g[0], "fold"] for g in groups])
    by_fold = {k: np.flatnonzero(fold_of_group == k) for k in np.unique(fold_of_group)}
    boots = {c: [] for c in conds}
    for _ in range(args.n_boot):
        idx = np.concatenate([groups[g] for k, gs in by_fold.items() for g in rng.choice(gs, size=len(gs), replace=True)])
        for c in conds:
            boots[c].append(score(y[idx], P[c][idx]))
    boots = {c: pd.DataFrame(v) for c, v in boots.items()}

    metric_names = ["accuracy", "macro_f1", "recall_moulting", "recall_post_moult"]
    rows = []
    for c in conds:
        point = score(y, P[c])
        per_fold = pd.DataFrame([score(y[(wide["fold"] == k).to_numpy()], P[c][(wide["fold"] == k).to_numpy()])
                                 for k in sorted(wide["fold"].unique())])
        r = {"condition": c, "n_images": len(y), "n_folds": wide["fold"].nunique()}
        for m in metric_names:
            r[m] = point[m]
            r[f"{m}_ci_low"], r[f"{m}_ci_high"] = np.percentile(boots[c][m], [2.5, 97.5])
            r[f"{m}_fold_mean"], r[f"{m}_fold_sd"] = per_fold[m].mean(), per_fold[m].std(ddof=1)
        rows.append(r)
    met = pd.DataFrame(rows)

    diffs = []
    pairs = [(c, REFERENCE) for c in conds if c not in (REFERENCE, "majority_baseline") and REFERENCE in conds]
    pairs += [(c, "majority_baseline") for c in conds if c not in ("majority_baseline",)]
    pairs += [(a, b) for a, b in PAPER_PAIRS if a in conds and b in conds and (a, b) not in pairs]
    for a, b in pairs:
        for m in ("accuracy", "macro_f1", "recall_post_moult"):
            d = boots[a][m].to_numpy() - boots[b][m].to_numpy()
            p_two = min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))
            diffs.append({"condition": a, "vs": b, "metric": m, "difference": score(y, P[a])[m] - score(y, P[b])[m],
                          "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5),
                          "p_bootstrap": max(p_two, 1 / args.n_boot)})
    dif = pd.DataFrame(diffs)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    met.to_csv(OUT_DIR / "metrics_ci.csv", index=False)
    dif.to_csv(OUT_DIR / "paired_differences.csv", index=False)
    lines = [f"# Cross-validation statistics\n", f"{len(y)} held-out images, {wide['fold'].nunique()} folds, "
             f"{args.n_boot} cluster-bootstrap resamples (observations within folds).\n",
             "| Condition | Accuracy [95% CI] | Macro-F1 [95% CI] | Post-moult recall [95% CI] | Macro-F1 fold mean ± SD |",
             "|---|---|---|---|---|"]
    for _, r in met.sort_values("macro_f1", ascending=False).iterrows():
        lines.append(f"| {r['condition']} | {r['accuracy']:.3f} [{r['accuracy_ci_low']:.3f}, {r['accuracy_ci_high']:.3f}] "
                     f"| {r['macro_f1']:.3f} [{r['macro_f1_ci_low']:.3f}, {r['macro_f1_ci_high']:.3f}] "
                     f"| {r['recall_post_moult']:.3f} [{r['recall_post_moult_ci_low']:.3f}, {r['recall_post_moult_ci_high']:.3f}] "
                     f"| {r['macro_f1_fold_mean']:.3f} ± {r['macro_f1_fold_sd']:.3f} |")
    lines += ["\n## Paired differences (A − B)\n", "| A | B | Metric | Difference [95% CI] | p |", "|---|---|---|---|---|"]
    for _, r in dif.iterrows():
        lines.append(f"| {r['condition']} | {r['vs']} | {r['metric']} | {r['difference']:+.3f} "
                     f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {r['p_bootstrap']:.4f} |")
    (OUT_DIR / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nsaved -> {OUT_DIR}")


if __name__ == "__main__":
    main()
