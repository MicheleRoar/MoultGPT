"""Observation-grouped K-fold cross-validation of the complete vision pipeline.

Answers the limitation stated in the paper's Discussion: the 125-image
validation subset was also used to compare configurations, so 0.712 / 0.691
is a development-set estimate. Here every fold is a held-out set that no
configuration choice was made on.

For each fold k (StratifiedGroupKFold on observation_id, same population,
stratification and seed as build_master_split.py, so fold 0 == master_split):
  1. write data/cv/fold_k/split.csv
  2. build a YOLO dataset for that split (symlinks, no image copies)
  3. train YOLO11n with exactly the hyperparameters of the reference run
     (args.yaml of runs/moult_bench_grouped/yolo11n_grouped_split)
  4. run unified_classifier_eval.py on that fold:
       - final pipeline: --backend standard --rescue
       - oracle boxes:   --oracle
  5. collect detector metrics (best epoch) and classification metrics.

Outputs (scripts/results/cv/):
  cv_per_fold.csv   one row per fold and condition
  cv_summary.csv    mean, sd, and pooled (all held-out images together)
  fold_k_<condition>.csv  per-image predictions

Usage (from vision/):
  python scripts/pipeline/cross_validate_pipeline.py                 # 5 folds, everything
  python scripts/pipeline/cross_validate_pipeline.py --reuse_fold0   # fold 0 uses the existing
                                                                      # yolo_detect_GROUPED_SPLIT.pt
  python scripts/pipeline/cross_validate_pipeline.py --skip_train    # only re-run evaluation
Each YOLO training took ~22 min on the workstation GPU for the reference run.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

VISION_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = VISION_DIR / "data"
INAT_CSV = DATA_DIR / "inat_raw" / "inat_dataset.csv"
IMG_ROOT = DATA_DIR / "inat_raw"
CV_DIR = DATA_DIR / "cv"
RESULTS_DIR = VISION_DIR / "scripts" / "results" / "cv"
REF_ARGS = VISION_DIR / "scripts" / "training" / "runs" / "moult_bench_grouped" / "yolo11n_grouped_split" / "args.yaml"
REF_MODEL = VISION_DIR / "models" / "yolo_detect_GROUPED_SPLIT.pt"
EVAL_SCRIPT = VISION_DIR / "scripts" / "pipeline" / "unified_classifier_eval.py"
CLASS_MAP = {"organism": 0, "exuviae": 1}
SEED = 42

ap = argparse.ArgumentParser()
ap.add_argument("--n_splits", type=int, default=5)
ap.add_argument("--folds", type=str, default=None, help="Comma-separated subset of folds, e.g. 1,2")
ap.add_argument("--device", default=os.getenv("YOLO_DEVICE", "0"), help="YOLO training device")
ap.add_argument("--reuse_fold0", action="store_true",
                help="Fold 0 is identical to master_split.csv: reuse yolo_detect_GROUPED_SPLIT.pt instead of retraining.")
ap.add_argument("--skip_train", action="store_true", help="Reuse already trained fold detectors.")
ap.add_argument("--skip_eval", action="store_true")
args = ap.parse_args()


def has_box(row, prefix):
    for k in ("x", "y", "w", "h"):
        if pd.isna(row.get(f"{k}_{prefix}")):
            return False
    return float(row[f"w_{prefix}"]) > 0 and float(row[f"h_{prefix}"]) > 0


def to_yolo_line(cls_id, x, y, w, h, W, H):
    xc, yc = (x + w / 2) / W, (y + h / 2) / H
    return f"{cls_id} {xc:.6f} {yc:.6f} {w/W:.6f} {h/H:.6f}"


def make_folds(df):
    """Same population / stratification / seed as build_master_split.py."""
    pop = df[df["has_organism"] | df["has_exuviae"]].copy()
    obs = pop.groupby("observation_id")["stage"].agg(lambda s: s.mode()[0]).reset_index()
    sgkf = StratifiedGroupKFold(n_splits=args.n_splits, shuffle=True, random_state=SEED)
    return obs, list(sgkf.split(obs, obs["stage"], obs["observation_id"]))


def build_yolo_fold(df, split, fold_dir):
    """Same label format as build_yolo_dataset_grouped.py; symlinks instead of copies."""
    sub = df[df["has_organism"] | df["has_exuviae"]].merge(split, on="observation_id", how="inner")
    for s in ("train", "val"):
        (fold_dir / "images" / s).mkdir(parents=True, exist_ok=True)
        (fold_dir / "labels" / s).mkdir(parents=True, exist_ok=True)
    n, missing = 0, 0
    for _, row in sub.iterrows():
        fname = f"{row['observation_id']}_{row['photo_id']}.jpg"
        src = IMG_ROOT / row["stage"] / fname
        if not src.exists():
            missing += 1
            continue
        dst = fold_dir / "images" / row["split"] / fname
        if not dst.exists():
            os.symlink(src.resolve(), dst)
        with Image.open(src) as im:
            W, H = im.size
        lines = []
        if row["has_organism"]:
            lines.append(to_yolo_line(CLASS_MAP["organism"], row["x_organism"], row["y_organism"],
                                      row["w_organism"], row["h_organism"], W, H))
        if row["has_exuviae"]:
            lines.append(to_yolo_line(CLASS_MAP["exuviae"], row["x_exuviae"], row["y_exuviae"],
                                      row["w_exuviae"], row["h_exuviae"], W, H))
        (fold_dir / "labels" / row["split"] / fname.replace(".jpg", ".txt")).write_text("\n".join(lines))
        n += 1
    (fold_dir / "data.yaml").write_text(
        f"path: {fold_dir.resolve()}\ntrain: images/train\nval: images/val\n\nnames:\n  0: organism\n  1: exuviae\n")
    return n, missing


def train_yolo(fold_dir, k):
    """Train with the reference run's hyperparameters; only data/project/name/device change."""
    from ultralytics import YOLO
    ref = yaml.safe_load(REF_ARGS.read_text())
    keep = ["epochs", "patience", "batch", "imgsz", "cache", "workers", "optimizer", "seed", "deterministic",
            "cos_lr", "close_mosaic", "amp", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs",
            "warmup_momentum", "warmup_bias_lr", "box", "cls", "dfl", "hsv_h", "hsv_s", "hsv_v", "degrees",
            "translate", "scale", "shear", "perspective", "flipud", "fliplr", "mosaic", "mixup",
            "copy_paste", "copy_paste_mode", "auto_augment", "erasing", "rect", "pretrained"]
    train_args = {k_: ref[k_] for k_ in keep if k_ in ref}
    project = VISION_DIR / "scripts" / "training" / "runs" / "cv"
    model = YOLO(ref.get("model", "yolo11n.pt"))
    model.train(data=str(fold_dir / "data.yaml"), project=str(project), name=f"fold_{k}",
                exist_ok=True, device=args.device, **train_args)
    return project / f"fold_{k}"


def detector_metrics(run_dir):
    r = pd.read_csv(run_dir / "results.csv")
    r.columns = [c.strip() for c in r.columns]
    fit = 0.1 * r["metrics/mAP50(B)"] + 0.9 * r["metrics/mAP50-95(B)"]  # ultralytics best.pt criterion
    b = r.loc[fit.idxmax()]
    return {"det_best_epoch": int(b["epoch"]), "det_epochs_run": int(r["epoch"].max()),
            "det_precision": b["metrics/precision(B)"], "det_recall": b["metrics/recall(B)"],
            "det_map50": b["metrics/mAP50(B)"], "det_map50_95": b["metrics/mAP50-95(B)"]}


def class_metrics(pred_csv):
    d = pd.read_csv(pred_csv)
    y, p = d["true_stage"], d["pred_detector"].fillna("UNRESOLVED")
    out = {"n": len(d), "correct": int((y == p).sum()), "accuracy": float((y == p).mean()),
           "unresolved": int((p == "UNRESOLVED").sum())}
    f1s = []
    for c, tag in (("moulting", "moult"), ("post-moult", "post")):
        tp = int(((y == c) & (p == c)).sum()); fp = int(((y != c) & (p == c)).sum()); fn = int(((y == c) & (p != c)).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        out.update({f"{tag}_precision": pr, f"{tag}_recall": rc, f"{tag}_f1": f1})
        f1s.append(f1)
    out["macro_f1"] = float(np.mean(f1s))
    return out


def main():
    df = pd.read_csv(INAT_CSV)
    df["has_organism"] = df.apply(lambda r: has_box(r, "organism"), axis=1)
    df["has_exuviae"] = df.apply(lambda r: has_box(r, "exuviae"), axis=1)
    obs, folds = make_folds(df)
    selected = range(args.n_splits) if args.folds is None else [int(x) for x in args.folds.split(",")]

    master = DATA_DIR / "master_split.csv"
    if master.exists():
        m = pd.read_csv(master)
        f0 = set(obs.loc[folds[0][1], "observation_id"])
        same = f0 == set(m.loc[m["split"] == "val", "observation_id"])
        print(f"fold 0 identical to master_split.csv: {same}")
        if args.reuse_fold0 and not same:
            sys.exit("fold 0 differs from master_split.csv, --reuse_fold0 would be wrong")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in selected:
        tr, va = folds[k]
        split = obs[["observation_id"]].copy()
        split["split"] = "train"
        split.loc[va, "split"] = "val"
        fold_dir = CV_DIR / f"fold_{k}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        split_csv = fold_dir / "split.csv"
        split.to_csv(split_csv, index=False)
        print(f"\n===== fold {k}: train_obs={len(tr)} val_obs={len(va)} =====")

        if args.reuse_fold0 and k == 0:
            model_path, run_dir = REF_MODEL, REF_ARGS.parent
        else:
            run_dir = VISION_DIR / "scripts" / "training" / "runs" / "cv" / f"fold_{k}"
            if not args.skip_train:
                n, missing = build_yolo_fold(df, split, fold_dir)
                print(f"yolo dataset: images={n} missing={missing}")
                run_dir = train_yolo(fold_dir, k)
            model_path = run_dir / "weights" / "best.pt"
        det = detector_metrics(run_dir)

        if args.skip_eval:
            continue
        for cond, extra in (("pipeline", ["--backend", "standard", "--rescue"]), ("oracle", ["--oracle"])):
            out_csv = RESULTS_DIR / f"fold_{k}_{cond}.csv"
            cmd = [sys.executable, str(EVAL_SCRIPT), "--model", str(model_path), "--split_csv", str(split_csv),
                   "--out_csv", str(out_csv)] + extra
            print(" ".join(cmd))
            subprocess.run(cmd, check=True, cwd=VISION_DIR)
            rows.append({"fold": k, "condition": cond, "val_obs": len(va), **det, **class_metrics(out_csv)})
        pd.DataFrame(rows).to_csv(RESULTS_DIR / "cv_per_fold.csv", index=False)

    if not rows:
        return
    per = pd.DataFrame(rows)
    per.to_csv(RESULTS_DIR / "cv_per_fold.csv", index=False)
    summary = []
    metric_cols = [c for c in per.columns if c not in ("fold", "condition", "val_obs", "n", "correct", "unresolved",
                                                        "det_best_epoch", "det_epochs_run")]
    for cond, g in per.groupby("condition"):
        s = {"condition": cond, "folds": len(g), "n_total": int(g["n"].sum())}
        for c in metric_cols:
            s[f"{c}_mean"] = g[c].mean()
            s[f"{c}_sd"] = g[c].std(ddof=1) if len(g) > 1 else float("nan")
        pooled = pd.concat([pd.read_csv(RESULTS_DIR / f"fold_{k}_{cond}.csv") for k in g["fold"]])
        tmp = RESULTS_DIR / f"_pooled_{cond}.csv"
        pooled.to_csv(tmp, index=False)
        for c, v in class_metrics(tmp).items():
            s[f"pooled_{c}"] = v
        tmp.unlink()
        summary.append(s)
    summ = pd.DataFrame(summary)
    summ.to_csv(RESULTS_DIR / "cv_summary.csv", index=False)
    print("\n===== summary =====")
    for _, s in summ.iterrows():
        print(f"{s['condition']}: accuracy {s['accuracy_mean']:.3f} ± {s['accuracy_sd']:.3f}, "
              f"macro-F1 {s['macro_f1_mean']:.3f} ± {s['macro_f1_sd']:.3f} "
              f"(pooled over {s['n_total']} images: acc {s['pooled_accuracy']:.3f}, macro-F1 {s['pooled_macro_f1']:.3f})")
    print(f"saved -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
