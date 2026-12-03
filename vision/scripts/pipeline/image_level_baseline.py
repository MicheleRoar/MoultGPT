"""Image-level baselines without a detector, on exactly the same folds and images.

Answers the reviewer question "why not classify the whole photograph
directly?". For each fold of cross_validate_pipeline.py (data/cv/fold_k/split.csv)
the training / validation images are the same as for the unified classifier
(images with both an organism and an exuviae box, stage moulting or post-moult).

Methods (--methods, comma-separated):
  cnn_iv   same, but the checkpoint is selected on inner-validation observations of the training
           fold (same as detector_benchmark.py) instead of on the test fold: the fair comparison
  cnn      fine-tune an ImageNet-pretrained classifier end to end on the whole
           image (ultralytics YOLO11s-cls by default, --cls_model to change)
  bioclip  frozen BioCLIP-2 image embedding of the whole image + class-weighted
           logistic regression (needs `pip install open_clip_torch`; the model
           is downloaded from Hugging Face on first use)

Outputs (scripts/results/cv_imagecls/):
  fold_k_<method>.csv   per-image predictions, same columns as the pipeline CSVs
  summary.csv           per fold and method: accuracy, macro-F1, recalls

Usage (from vision/):
  python scripts/pipeline/image_level_baseline.py --methods cnn,bioclip --device 0
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

VISION_DIR = Path(__file__).resolve().parents[2]
FEATURES_CSV = VISION_DIR / "data" / "annotated_features.csv"
IMAGE_ROOT = VISION_DIR / "data" / "inat_raw"
CV_DIR = VISION_DIR / "data" / "cv"
DATA_OUT = VISION_DIR / "data" / "cv_imagecls"
RESULTS_DIR = VISION_DIR / "scripts" / "results" / "cv_imagecls"
RUNS_DIR = VISION_DIR / "scripts" / "training" / "runs" / "cv_imagecls"
CLASSES = ["moulting", "post-moult"]
SEED = 42

ap = argparse.ArgumentParser()
ap.add_argument("--methods", default="cnn,bioclip")
ap.add_argument("--folds", default="0,1,2,3,4")
ap.add_argument("--device", default="0")
ap.add_argument("--cls_model", default="yolo11s-cls.pt")
ap.add_argument("--imgsz", type=int, default=512)
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--patience", type=int, default=20)
ap.add_argument("--batch", type=int, default=32)
args = ap.parse_args()

# no experiment loggers (MLflow / W&B were installed with rfdetr[loggers]); in memory only, the shared
# ultralytics settings file is not modified
os.environ["WANDB_DISABLED"] = "true"
try:
    from ultralytics.utils import SETTINGS as _UL_SETTINGS
    for _k in ("mlflow", "wandb", "comet", "clearml", "dvc", "neptune", "raytune"):
        if _k in _UL_SETTINGS:
            dict.__setitem__(_UL_SETTINGS, _k, False)
except Exception as _e:
    print(f"could not disable ultralytics loggers: {_e}")


def fold_rows(k):
    """Same selection as unified_classifier_eval.py."""
    df = pd.read_csv(FEATURES_CSV)
    split = pd.read_csv(CV_DIR / f"fold_{k}" / "split.csv")
    both = df[(df["has_organism_box"] == 1) & (df["has_exuviae_box"] == 1) & (df["stage"] != "pre-moult")].copy()
    both = both.merge(split, on="observation_id", how="inner").reset_index(drop=True)
    both = both[both["stage"].isin(CLASSES)]
    both["img_path"] = [IMAGE_ROOT / s / f for s, f in zip(both["stage"], both["filename"])]
    both = both[[p.exists() for p in both["img_path"]]]
    return both[both["split"] == "train"].reset_index(drop=True), both[both["split"] == "val"].reset_index(drop=True)


def innerval_observations(k, n_splits=7):
    """Same inner-validation observations as detector_benchmark.py (early stopping without the test fold)."""
    from sklearn.model_selection import StratifiedGroupKFold
    df = pd.read_csv(VISION_DIR / "data" / "inat_raw" / "inat_dataset.csv")

    def has(r, p):
        v = [r.get(f"{a}_{p}") for a in "xywh"]
        return not any(pd.isna(x) for x in v) and float(v[2]) > 0 and float(v[3]) > 0
    df = df[df.apply(lambda r: has(r, "organism") or has(r, "exuviae"), axis=1)]
    df["path"] = [IMAGE_ROOT / s_ / f"{o}_{p}.jpg" for s_, o, p in zip(df["stage"], df["observation_id"], df["photo_id"])]
    df = df[[p.exists() for p in df["path"]]]
    split = pd.read_csv(CV_DIR / f"fold_{k}" / "split.csv")
    obs = df.groupby("observation_id")["stage"].agg(lambda s_: s_.mode()[0]).reset_index().merge(split, on="observation_id")
    tr = obs[obs["split"] == "train"].reset_index(drop=True)
    _, iv = next(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
                 .split(tr, tr["stage"], tr["observation_id"]))
    return set(tr.loc[iv, "observation_id"])


def metrics(d):
    y, p = d["true_stage"], d["pred_detector"].fillna("UNRESOLVED")
    out = {"n": len(d), "accuracy": float((y == p).mean())}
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


def run_cnn(k, train, val, innerval=False):
    """innerval=False: checkpoint chosen on the test fold (as in the first run, optimistic);
    innerval=True: checkpoint chosen on inner-validation observations of the training fold (fair protocol)."""
    from ultralytics import YOLO
    root = DATA_OUT / (f"fold_{k}_iv" if innerval else f"fold_{k}")
    fit_rows, sel_rows = train, val
    if innerval:
        iv = innerval_observations(k)
        fit_rows, sel_rows = train[~train["observation_id"].isin(iv)], train[train["observation_id"].isin(iv)]
    for part, rows in (("train", fit_rows), ("val", sel_rows)):
        for c in CLASSES:
            (root / part / c).mkdir(parents=True, exist_ok=True)
        for _, r in rows.iterrows():
            dst = root / part / r["stage"] / r["filename"]
            if not dst.exists():
                os.symlink(Path(r["img_path"]).resolve(), dst)
    name = f"fold_{k}_{Path(args.cls_model).stem}" + ("_iv" if innerval else "")
    model = YOLO(args.cls_model)
    model.train(data=str(root), epochs=args.epochs, patience=args.patience, imgsz=args.imgsz, batch=args.batch,
                device=args.device, seed=SEED, deterministic=True, project=str(RUNS_DIR), name=name,
                exist_ok=True, plots=False, verbose=False)
    best = YOLO(str(RUNS_DIR / name / "weights" / "best.pt"))
    preds = []
    for _, r in val.iterrows():
        res = best.predict(str(r["img_path"]), imgsz=args.imgsz, device=args.device, verbose=False)[0]
        preds.append(res.names[int(res.probs.top1)])
    return pd.DataFrame({"filename": val["filename"], "true_stage": val["stage"],
                         "pred_detector": preds, "branch_detector": f"image_{Path(args.cls_model).stem}"})


_BIOCLIP = {}


def bioclip_embeddings(paths):
    import open_clip
    import torch
    from PIL import Image
    if "model" not in _BIOCLIP:
        dev = f"cuda:{args.device}" if str(args.device).isdigit() else args.device
        model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
        _BIOCLIP.update(model=model.to(dev).eval(), preprocess=preprocess, device=dev, cache={})
        cache_file = DATA_OUT / "bioclip2_embeddings.npz"
        if cache_file.exists():
            z = np.load(cache_file, allow_pickle=True)
            _BIOCLIP["cache"] = dict(zip(z["keys"].tolist(), z["emb"]))
    cache = _BIOCLIP["cache"]
    todo = [p for p in paths if str(p) not in cache]
    with torch.no_grad():
        for i in range(0, len(todo), 32):
            chunk = todo[i:i + 32]
            x = torch.stack([_BIOCLIP["preprocess"](Image.open(p).convert("RGB")) for p in chunk]).to(_BIOCLIP["device"])
            e = _BIOCLIP["model"].encode_image(x)
            e = (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()
            for p, v in zip(chunk, e):
                cache[str(p)] = v
    if todo:
        DATA_OUT.mkdir(parents=True, exist_ok=True)
        np.savez(DATA_OUT / "bioclip2_embeddings.npz", keys=np.array(list(cache.keys())), emb=np.stack(list(cache.values())))
    return np.stack([cache[str(p)] for p in paths])


def run_bioclip(k, train, val):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    Xtr, Xva = bioclip_embeddings(list(train["img_path"])), bioclip_embeddings(list(val["img_path"]))
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000,
                                                             random_state=SEED))
    clf.fit(Xtr, train["stage"])
    return pd.DataFrame({"filename": val["filename"], "true_stage": val["stage"],
                         "pred_detector": clf.predict(Xva), "branch_detector": "image_bioclip2_logreg"})


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_csv = RESULTS_DIR / "summary.csv"
    rows = pd.read_csv(summary_csv).to_dict("records") if summary_csv.exists() else []
    for method in [m.strip() for m in args.methods.split(",") if m.strip()]:
        for k in [int(x) for x in args.folds.split(",")]:
            t0 = time.time()
            train, val = fold_rows(k)
            print(f"\n===== {method} fold {k}: train={len(train)} val={len(val)} =====", flush=True)
            try:
                if method in ("cnn", "cnn_iv"):
                    out = run_cnn(k, train, val, innerval=(method == "cnn_iv"))
                else:
                    out = run_bioclip(k, train, val)
            except Exception as e:  # keep going with the other method/folds
                print(f"!!! {method} fold {k} failed: {e}", flush=True)
                continue
            out.to_csv(RESULTS_DIR / f"fold_{k}_{method}.csv", index=False)
            m = metrics(out)
            print(f"{method} fold {k}: accuracy={m['accuracy']:.3f} macro_f1={m['macro_f1']:.3f} "
                  f"post-moult recall={m['post_recall']:.3f} ({time.time() - t0:.0f}s)", flush=True)
            rows = [r for r in rows if not (r["method"] == method and r["fold"] == k)]
            rows.append({"method": method, "fold": k, **m})
            pd.DataFrame(rows).sort_values(["method", "fold"]).to_csv(summary_csv, index=False)
    if rows:
        s = pd.DataFrame(rows)
        for method, g in s.groupby("method"):
            print(f"{method}: accuracy {g['accuracy'].mean():.3f} ± {g['accuracy'].std(ddof=1):.3f}, "
                  f"macro-F1 {g['macro_f1'].mean():.3f} ± {g['macro_f1'].std(ddof=1):.3f} over {len(g)} folds")


if __name__ == "__main__":
    main()
