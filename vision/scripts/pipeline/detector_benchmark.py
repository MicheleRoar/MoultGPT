"""Benchmark of detection methods inside the observation-grouped 5-fold cross-validation.

The detector is the bottleneck of the vision pipeline (oracle boxes: macro-F1
~0.74; detector boxes: ~0.60). This script compares several ways of obtaining
the organism / exuviae boxes, all with the SAME annotations, folds and
downstream classifier, and reports both detection quality and the final
moulting vs post-moult performance.

Protocol (identical for every method):
  * folds: data/cv/fold_k/split.csv (written by cross_validate_pipeline.py);
  * inner validation: ~15% of each fold's TRAINING observations (grouped,
    stratified) are held out for early stopping / checkpoint selection, so the
    evaluation images of the fold are never seen during training or model
    selection (stricter than the reference run, whose checkpoint was selected
    on the evaluation partition);
  * evaluation images: the fold's validation images with both boxes annotated
    and stage moulting / post-moult (as in unified_classifier_eval.py);
  * downstream: the unified class-weighted XGBoost of unified_classifier_eval.py
    (imported, not copied), trained on the fold's training images;
  * rescue: if the primary pass returns no box at all, the same detector is
    run again on overlapping 900 px tiles + the full image at confidence 0.10
    (generic tiler, identical for all methods).

Methods (--methods, comma-separated):
  yolo11n, yolo11s, yolo11m   ultralytics YOLO, reference hyperparameters
  rtdetr                      ultralytics RT-DETR-L (transformer detector)
  rfdetr                      RF-DETR Base (DINOv2 backbone; `pip install rfdetr`)
  tiled                       YOLO11n trained and run on 1024 px tiles of the original images
  singleclass                 YOLO11n with one class ("arthropod or exuviae"), then a
                              BioCLIP-2 crop classifier decides organism vs exuviae
                              (needs open_clip_torch)

Outputs:
  scripts/results/cv_detbench/fold_k_<method>.csv     per-image pipeline predictions + box quality
  scripts/results/cv_detbench/detection_metrics.csv   per fold and method
  scripts/results/cv_detbench/summary.md              mean ± SD over folds
  (bootstrap_ci.py picks the per-image files up as "<method>[detbench]")

Usage (from vision/):
  python scripts/pipeline/detector_benchmark.py --methods yolo11n,yolo11s,singleclass,tiled --device 0
  python scripts/pipeline/detector_benchmark.py --methods yolo11m,rtdetr,rfdetr --device 0
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

VISION_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

ap = argparse.ArgumentParser()
ap.add_argument("--methods", default="yolo11n,yolo11s,singleclass,tiled")
ap.add_argument("--folds", default="0,1,2,3,4")
ap.add_argument("--device", default="0")
ap.add_argument("--inner_splits", type=int, default=7, help="1/inner_splits of training observations -> inner validation")
ap.add_argument("--epochs", type=int, default=None, help="Override epochs (default: reference run, 300)")
ap.add_argument("--patience", type=int, default=None, help="Override early-stopping patience (default: reference, 60)")
ap.add_argument("--retrain", action="store_true", help="Retrain even if a finished detector exists")
args = ap.parse_args()

# Installing rfdetr[loggers] brought MLflow / W&B into the environment; ultralytics would then turn on their
# callbacks automatically (and MLflow's file store refuses to start). No experiment loggers in this benchmark.
# Disabled in memory only (dict.__setitem__ skips ultralytics' auto-save), so the user-wide ultralytics settings
# file used by other projects is NOT modified.
os.environ["WANDB_DISABLED"] = "true"
try:
    from ultralytics.utils import SETTINGS as _UL_SETTINGS
    for _k in ("mlflow", "wandb", "comet", "clearml", "dvc", "neptune", "raytune"):
        if _k in _UL_SETTINGS:
            dict.__setitem__(_UL_SETTINGS, _k, False)
except Exception as _e:
    print(f"could not disable ultralytics loggers: {_e}")

# The classifier, features and filtering come from unified_classifier_eval.py itself.
_argv = sys.argv
sys.argv = [_argv[0], "--device", str(args.device)]
import unified_classifier_eval as uce  # noqa: E402
sys.argv = _argv

DATA = VISION_DIR / "data"
INAT_CSV = DATA / "inat_raw" / "inat_dataset.csv"
IMG_ROOT = DATA / "inat_raw"
CV_DIR = DATA / "cv"
BENCH_DATA = DATA / "detbench"
RUNS = VISION_DIR / "scripts" / "training" / "runs" / "detbench"
RESULTS = VISION_DIR / "scripts" / "results" / "cv_detbench"
REF_ARGS = VISION_DIR / "scripts" / "training" / "runs" / "moult_bench_grouped" / "yolo11n_grouped_split" / "args.yaml"
SEED = 42
PRIMARY_CONF, RESCUE_CONF, RESCUE_SLICE, RESCUE_OVERLAP = 0.35, 0.10, 900, 0.35
INFER_IMGSZ = 1024  # same as unified_classifier_eval.py (standard backend)
CLASS_MAP = {"organism": 0, "exuviae": 1}


# ───────────────────────── data ─────────────────────────
def has_box(row, prefix):
    for k in ("x", "y", "w", "h"):
        if pd.isna(row.get(f"{k}_{prefix}")):
            return False
    return float(row[f"w_{prefix}"]) > 0 and float(row[f"h_{prefix}"]) > 0


def load_inat():
    df = pd.read_csv(INAT_CSV)
    df["has_organism"] = df.apply(lambda r: has_box(r, "organism"), axis=1)
    df["has_exuviae"] = df.apply(lambda r: has_box(r, "exuviae"), axis=1)
    df = df[df["has_organism"] | df["has_exuviae"]].copy()
    df["fname"] = df["observation_id"].astype(str) + "_" + df["photo_id"].astype(str) + ".jpg"
    df["path"] = [IMG_ROOT / s / f for s, f in zip(df["stage"], df["fname"])]
    return df[[p.exists() for p in df["path"]]].reset_index(drop=True)


def inner_split(df, k):
    """train / inner-val / test membership for fold k (observation-grouped)."""
    split = pd.read_csv(CV_DIR / f"fold_{k}" / "split.csv")
    obs = df.groupby("observation_id")["stage"].agg(lambda s: s.mode()[0]).reset_index().merge(split, on="observation_id")
    tr = obs[obs["split"] == "train"].reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=args.inner_splits, shuffle=True, random_state=SEED)
    _, iv = next(sgkf.split(tr, tr["stage"], tr["observation_id"]))
    role = dict(zip(obs["observation_id"], obs["split"].map({"train": "train", "val": "test"})))
    for o in tr.loc[iv, "observation_id"]:
        role[o] = "innerval"
    return role


def gt_boxes(row):
    out = {}
    for c in ("organism", "exuviae"):
        if row[f"has_{c}"]:
            x, y, w, h = (float(row[f"{a}_{c}"]) for a in ("x", "y", "w", "h"))
            out[c] = [x, y, x + w, y + h]
    return out


def yolo_line(cls_id, b, W, H):
    x1, y1, x2, y2 = b
    return f"{cls_id} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        os.symlink(Path(src).resolve(), dst)


def build_yolo_dataset(df, role, root, single_class=False):
    """images/labels for train (train) and innerval (val); test images are not included."""
    for _, r in df.iterrows():
        part = {"train": "train", "innerval": "val"}.get(role.get(r["observation_id"]))
        if part is None:
            continue
        link(r["path"], root / "images" / part / r["fname"])
        with Image.open(r["path"]) as im:
            W, H = im.size
        lines = [yolo_line(0 if single_class else CLASS_MAP[c], b, W, H) for c, b in gt_boxes(r).items()]
        lbl = root / "labels" / part / r["fname"].replace(".jpg", ".txt")
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text("\n".join(lines))
    names = "  0: object\n" if single_class else "  0: organism\n  1: exuviae\n"
    (root / "data.yaml").write_text(f"path: {root.resolve()}\ntrain: images/train\nval: images/val\n\nnames:\n{names}")
    return root / "data.yaml"


def build_tiled_dataset(df, role, root, tile=1024, overlap=0.2):
    """1024 px tiles from the ORIGINAL images; boxes clipped to tiles (kept if >= 30% visible)."""
    step = int(tile * (1 - overlap))
    rng = np.random.default_rng(SEED)
    for _, r in df.iterrows():
        part = {"train": "train", "innerval": "val"}.get(role.get(r["observation_id"]))
        if part is None:
            continue
        with Image.open(r["path"]) as im0:
            im = im0.convert("RGB")
        W, H = im.size
        boxes = gt_boxes(r)
        xs = list(range(0, max(W - tile, 0) + 1, step)) or [0]
        ys = list(range(0, max(H - tile, 0) + 1, step)) or [0]
        if xs[-1] + tile < W:
            xs.append(W - tile)
        if ys[-1] + tile < H:
            ys.append(H - tile)
        for tx in xs:
            for ty in ys:
                tw, th = min(tile, W - tx), min(tile, H - ty)
                lines = []
                for c, (x1, y1, x2, y2) in boxes.items():
                    cx1, cy1, cx2, cy2 = max(x1, tx), max(y1, ty), min(x2, tx + tw), min(y2, ty + th)
                    if cx2 <= cx1 or cy2 <= cy1:
                        continue
                    if (cx2 - cx1) * (cy2 - cy1) < 0.3 * (x2 - x1) * (y2 - y1):
                        continue
                    lines.append(yolo_line(CLASS_MAP[c], [cx1 - tx, cy1 - ty, cx2 - tx, cy2 - ty], tw, th))
                if not lines and rng.random() > 0.15:  # keep ~15% of empty tiles as negatives
                    continue
                name = f"{r['fname'][:-4]}_{tx}_{ty}"
                img_dst = root / "images" / part / f"{name}.jpg"
                img_dst.parent.mkdir(parents=True, exist_ok=True)
                if not img_dst.exists():
                    im.crop((tx, ty, tx + tw, ty + th)).save(img_dst, quality=95)
                lbl = root / "labels" / part / f"{name}.txt"
                lbl.parent.mkdir(parents=True, exist_ok=True)
                lbl.write_text("\n".join(lines))
    (root / "data.yaml").write_text(f"path: {root.resolve()}\ntrain: images/train\nval: images/val\n\n"
                                     "names:\n  0: organism\n  1: exuviae\n")
    return root / "data.yaml"


def build_coco_dataset(df, role, root):
    """RF-DETR layout: train/ valid/ test/ each with _annotations.coco.json."""
    parts = {"train": "train", "innerval": "valid", "test": "test"}
    coco = {p: {"images": [], "annotations": [], "categories": [
        {"id": 0, "name": "organism", "supercategory": "none"},
        {"id": 1, "name": "exuviae", "supercategory": "none"}]} for p in parts.values()}
    ann_id = 0
    for i, r in df.iterrows():
        part = parts.get(role.get(r["observation_id"]))
        if part is None:
            continue
        link(r["path"], root / part / r["fname"])
        with Image.open(r["path"]) as im:
            W, H = im.size
        coco[part]["images"].append({"id": int(i), "file_name": r["fname"], "width": W, "height": H})
        for c, (x1, y1, x2, y2) in gt_boxes(r).items():
            coco[part]["annotations"].append({"id": ann_id, "image_id": int(i), "category_id": CLASS_MAP[c],
                                              "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1),
                                              "iscrowd": 0})
            ann_id += 1
    for p, c in coco.items():
        (root / p).mkdir(parents=True, exist_ok=True)
        (root / p / "_annotations.coco.json").write_text(json.dumps(c))
    return root


# ───────────────────────── training ─────────────────────────
def ref_train_args():
    ref = yaml.safe_load(REF_ARGS.read_text())
    keep = ["epochs", "patience", "batch", "imgsz", "cache", "workers", "optimizer", "seed", "deterministic",
            "cos_lr", "close_mosaic", "amp", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs",
            "warmup_momentum", "warmup_bias_lr", "box", "cls", "dfl", "hsv_h", "hsv_s", "hsv_v", "degrees",
            "translate", "scale", "shear", "perspective", "flipud", "fliplr", "mosaic", "mixup",
            "copy_paste", "copy_paste_mode", "auto_augment", "erasing", "rect", "pretrained"]
    a = {k: ref[k] for k in keep if k in ref}
    # Data-loading settings only (they do not change what is learned): the reference run cached all images in
    # RAM in every dataloader worker, which on a shared machine fills RAM + swap and slows training ~60x.
    # cache="disk" is also the setting ultralytics documents as deterministic.
    a["cache"] = os.getenv("YOLO_CACHE", "disk")
    a["workers"] = int(os.getenv("YOLO_WORKERS", "4"))
    if args.epochs:
        a["epochs"] = args.epochs
    if args.patience:
        a["patience"] = args.patience
    return a


def train_ultralytics(method, data_yaml, run_dir):
    from ultralytics import YOLO, RTDETR
    a = ref_train_args()
    if method == "rtdetr":
        # transformer detector: its own recommended optimisation settings, no mosaic/mixup
        model = RTDETR("rtdetr-l.pt")
        # batch 8 by default: shorter CUDA kernels, so the display watchdog of a GPU that also drives the
        # screen does not kill them ("the launch timed out and was terminated")
        a.update(lr0=1e-4, lrf=0.01, warmup_epochs=3, mosaic=0.0, mixup=0.0, copy_paste=0.0, imgsz=1024,
                 batch=int(os.getenv("RTDETR_BATCH", "8")), epochs=min(a.get("epochs", 300), 150),
                 patience=min(a.get("patience", 60), 30), box=7.5, cls=1.0)
        a.pop("dfl", None)
    else:
        weights = {"yolo11n": "yolo11n.pt", "yolo11s": "yolo11s.pt", "yolo11m": "yolo11m.pt",
                   "tiled": "yolo11n.pt", "singleclass": "yolo11n.pt"}[method]
        model = YOLO(weights)
        if os.getenv("YOLO_BATCH"):
            a["batch"] = int(os.getenv("YOLO_BATCH"))
        if method == "tiled":
            # ~5x more (tile) images per epoch than the whole-image runs: fewer epochs, same early stopping logic
            a.update(imgsz=1024, epochs=min(a.get("epochs", 300), 150), patience=min(a.get("patience", 60), 30))
    model.train(data=str(data_yaml), project=str(run_dir.parent), name=run_dir.name, exist_ok=True,
                device=args.device, plots=False, **a)
    batch = getattr(getattr(model, "trainer", None), "batch_size", None)
    return run_dir / "weights" / "best.pt", {"batch": batch, "imgsz": a.get("imgsz")}


def train_rfdetr(coco_root, run_dir):
    from rfdetr import RFDETRBase
    model = RFDETRBase(resolution=728)
    model.train(dataset_dir=str(coco_root), epochs=args.epochs or 100, batch_size=4, grad_accum_steps=4,
                lr=1e-4, output_dir=str(run_dir), early_stopping=True)
    for name in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth"):
        if (run_dir / name).exists():
            return run_dir / name, {"batch": 16, "imgsz": 728}
    raise FileNotFoundError(f"no RF-DETR checkpoint in {run_dir}")


# ───────────────────────── inference ─────────────────────────
class Detector:
    def __init__(self, method, weights):
        self.method = method
        if method == "rfdetr":
            from rfdetr import RFDETRBase
            self.model = RFDETRBase(pretrain_weights=str(weights), resolution=728)
            self.id_offset = None
        else:
            from ultralytics import YOLO, RTDETR
            self.model = RTDETR(str(weights)) if method == "rtdetr" else YOLO(str(weights))

    def raw(self, pil, conf, imgsz=INFER_IMGSZ):
        """list of (box xyxy, score, class_name) on a PIL image."""
        out = []
        if self.method == "rfdetr":
            det = self.model.predict(pil, threshold=conf)
            ids = np.asarray(det.class_id).astype(int)
            if self.id_offset is None and len(ids):
                self.id_offset = 1 if ids.min() >= 1 and ids.max() >= 2 else 0
            for b, s, c in zip(det.xyxy, det.confidence, ids):
                c = c - (self.id_offset or 0)
                out.append(([float(v) for v in b], float(s), "exuviae" if c == 1 else "organism"))
            return out
        r = self.model.predict(pil, imgsz=imgsz, conf=conf, iou=0.45, device=args.device, verbose=False)[0]
        if r.boxes is not None:
            for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
                name = "object" if self.method == "singleclass" else uce.bucket(c, r.names)
                out.append(([float(v) for v in b], float(s), name))
        return out

    def tiled(self, pil, conf, tile, overlap, imgsz, with_full=True):
        W, H = pil.size
        step = max(1, int(tile * (1 - overlap)))
        xs = list(range(0, max(W - tile, 0) + 1, step)) or [0]
        ys = list(range(0, max(H - tile, 0) + 1, step)) or [0]
        if xs[-1] + tile < W:
            xs.append(max(W - tile, 0))
        if ys[-1] + tile < H:
            ys.append(max(H - tile, 0))
        dets = self.raw(pil, conf, imgsz) if with_full else []
        for tx in xs:
            for ty in ys:
                crop = pil.crop((tx, ty, min(tx + tile, W), min(ty + tile, H)))
                for b, s, c in self.raw(crop, conf, imgsz):
                    dets.append(([b[0] + tx, b[1] + ty, b[2] + tx, b[3] + ty], s, c))
        return nms_per_class(dets, 0.5)


def nms_per_class(dets, thr):
    keep = []
    for c in {d[2] for d in dets}:
        cand = sorted([d for d in dets if d[2] == c], key=lambda d: -d[1])
        while cand:
            best = cand.pop(0)
            keep.append(best)
            cand = [d for d in cand if uce._iou_boxes(best[0], d[0]) <= thr]
    return keep


class CropClassifier:
    """BioCLIP-2 embedding of a box crop -> P(exuviae); trained on ground-truth crops."""

    def __init__(self):
        import open_clip
        import torch
        self.torch = torch
        self.dev = f"cuda:{args.device}" if str(args.device).isdigit() else args.device
        m, _, pre = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
        self.model, self.pre = m.to(self.dev).eval(), pre
        self.clf = None

    def embed(self, pil, boxes):
        crops = []
        for x1, y1, x2, y2 in boxes:
            pw, ph = 0.05 * (x2 - x1), 0.05 * (y2 - y1)
            crops.append(self.pre(pil.crop((max(0, x1 - pw), max(0, y1 - ph), min(pil.width, x2 + pw),
                                            min(pil.height, y2 + ph)))))
        with self.torch.no_grad():
            e = self.model.encode_image(self.torch.stack(crops).to(self.dev))
        return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()

    def fit(self, rows):
        from sklearn.linear_model import LogisticRegression
        X, y = [], []
        for _, r in rows.iterrows():
            g = gt_boxes(r)
            if not g:
                continue
            with Image.open(r["path"]) as im:
                pil = im.convert("RGB")
            e = self.embed(pil, list(g.values()))
            X.extend(e)
            y.extend([1 if c == "exuviae" else 0 for c in g])
        self.clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED).fit(np.array(X), y)

    def p_exuviae(self, pil, boxes):
        return self.clf.predict_proba(self.embed(pil, boxes))[:, 1] if boxes else np.array([])


def assign(dets, pil, crop_clf):
    """class-aware detections -> {'organism': [...], 'exuviae': [...]} (singleclass: crop classifier decides)."""
    out = {"organism": [], "exuviae": []}
    if crop_clf is not None:
        dets = sorted(dets, key=lambda d: -d[1])[:10]
        p = crop_clf.p_exuviae(pil, [d[0] for d in dets])
        for (b, s, _), pe in zip(dets, p):
            c = "exuviae" if pe >= 0.5 else "organism"
            out[c].append({"box": b, "conf": float(s * (pe if c == "exuviae" else 1 - pe))})
    else:
        for b, s, c in dets:
            out[c].append({"box": b, "conf": s})
    uce._filter_cross_overlap(out, uce.IOU_CROSS_NMS)
    best = {}
    for c in out:
        best[c] = max(out[c], key=lambda d: d["conf"])["box"] if out[c] else None
    return best["organism"], best["exuviae"]


# ───────────────────────── main loop ─────────────────────────
def main():
    df = load_inat()
    feats = pd.read_csv(uce.FEATURES_CSV)
    both = feats[(feats["has_organism_box"] == 1) & (feats["has_exuviae_box"] == 1)
                 & feats["stage"].isin(["moulting", "post-moult"])].copy()
    RESULTS.mkdir(parents=True, exist_ok=True)
    met_csv = RESULTS / "detection_metrics.csv"
    metrics = pd.read_csv(met_csv).to_dict("records") if met_csv.exists() else []
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    folds = [int(x) for x in args.folds.split(",")]

    for k in folds:
        role = inner_split(df, k)
        split = pd.read_csv(CV_DIR / f"fold_{k}" / "split.csv")
        rows = both.merge(split, on="observation_id")
        train_rows = rows[rows["split"] == "train"].reset_index(drop=True)
        test_rows = rows[rows["split"] == "val"].reset_index(drop=True)
        test_rows = test_rows[[(uce.IMAGE_ROOT / s / f).exists() for s, f in zip(test_rows["stage"], test_rows["filename"])]]
        n_inner = sum(1 for v in role.values() if v == "innerval")
        print(f"\n######## fold {k}: train images for classifier={len(train_rows)} test={len(test_rows)} "
              f"inner-val observations={n_inner}", flush=True)

        # downstream classifier: identical to unified_classifier_eval.py (class-weighted, masking augmentation)
        rng = np.random.default_rng(SEED)
        X_tr, y_tr = uce.build_augmented_training_set(train_rows, rng)
        spw = int((y_tr == 0).sum()) / max(int((y_tr == 1).sum()), 1)
        from xgboost import XGBClassifier
        clf = XGBClassifier(**{**uce.BEST_PARAMS, "scale_pos_weight": spw}).fit(X_tr, y_tr)

        for method in methods:
            t0 = time.time()
            run_dir = RUNS / method / f"fold_{k}"
            done = run_dir / "DONE.json"
            try:
                if done.exists() and not args.retrain:
                    info = json.loads(done.read_text())
                    weights = Path(info["weights"])
                    print(f"[{method}] reusing {weights}", flush=True)
                else:
                    if run_dir.exists():  # incomplete/aborted training: keep it, out of the way (nothing deleted)
                        aside = run_dir.with_name(f"fold_{k}_aborted_{time.strftime('%Y%m%d_%H%M%S')}")
                        run_dir.rename(aside)
                        print(f"[{method}] moved incomplete run -> {aside}", flush=True)
                    root = BENCH_DATA / method / f"fold_{k}"
                    if method == "rfdetr":
                        weights, info = train_rfdetr(build_coco_dataset(df, role, root), run_dir)
                    elif method == "tiled":
                        weights, info = train_ultralytics(method, build_tiled_dataset(df, role, root), run_dir)
                    else:
                        weights, info = train_ultralytics(method, build_yolo_dataset(df, role, root, method == "singleclass"), run_dir)
                    info.update(weights=str(weights), finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                                train_minutes=round((time.time() - t0) / 60, 1))
                    run_dir.mkdir(parents=True, exist_ok=True)
                    done.write_text(json.dumps(info))
                det = Detector(method, weights)
                crop_clf = None
                if method == "singleclass":
                    crop_clf = CropClassifier()
                    crop_clf.fit(df[df["observation_id"].map(role).isin(["train", "innerval"])])
            except Exception as e:
                print(f"!!! [{method}] fold {k} failed: {type(e).__name__}: {e}", flush=True)
                continue

            out = []
            for _, r in test_rows.iterrows():
                img_path = uce.IMAGE_ROOT / r["stage"] / r["filename"]
                pil = Image.open(img_path).convert("RGB")
                if method == "tiled":
                    dets = det.tiled(pil, PRIMARY_CONF, 1024, 0.2, 1024, with_full=True)
                else:
                    dets = det.raw(pil, PRIMARY_CONF)
                bo, be = assign(dets, pil, crop_clf)
                rescued = False
                if bo is None and be is None:
                    dets = det.tiled(pil, RESCUE_CONF, RESCUE_SLICE, RESCUE_OVERLAP,
                                     1024 if method == "tiled" else INFER_IMGSZ, with_full=True)
                    bo, be = assign(dets, pil, crop_clf)
                    rescued = bo is not None or be is not None
                pred, branch = uce.decide(bo, be, clf, pil, r["taxon_group"])
                go, ge = uce.gt_box(r, "organism"), uce.gt_box(r, "exuviae")
                out.append({"filename": r["filename"], "true_stage": r["stage"], "pred_detector": pred,
                            "observation_id": r["observation_id"], "taxon_group": r["taxon_group"],
                            "box_organism": json.dumps(bo), "box_exuviae": json.dumps(be),
                            "branch_detector": branch + ("_rescued" if rescued else ""),
                            "iou_organism": uce._iou_boxes(bo, go) if bo else 0.0,
                            "iou_exuviae": uce._iou_boxes(be, ge) if be else 0.0,
                            "found_organism": bo is not None, "found_exuviae": be is not None})
            res = pd.DataFrame(out)
            res.to_csv(RESULTS / f"fold_{k}_{method}.csv", index=False)
            acc, mf1, per = uce.score(res, "pred_detector")
            m = {"fold": k, "method": method, "n": len(res), "accuracy": acc, "macro_f1": mf1,
                 "post_recall": per[1][2], "moult_recall": per[0][2],
                 "organism_hit_iou50": float((res["iou_organism"] >= 0.5).mean()),
                 "exuviae_hit_iou50": float((res["iou_exuviae"] >= 0.5).mean()),
                 "both_hit_iou50": float(((res["iou_organism"] >= 0.5) & (res["iou_exuviae"] >= 0.5)).mean()),
                 "mean_iou_organism": float(res["iou_organism"].mean()),
                 "mean_iou_exuviae": float(res["iou_exuviae"].mean()),
                 "no_detection": int((res["branch_detector"] == "no_detection").sum()),
                 "rescued": int(res["branch_detector"].str.endswith("_rescued").sum()),
                 "batch": info.get("batch"), "imgsz": info.get("imgsz"),
                 "train_minutes": info.get("train_minutes")}
            metrics = [x for x in metrics if not (x["fold"] == k and x["method"] == method)] + [m]
            pd.DataFrame(metrics).sort_values(["method", "fold"]).to_csv(met_csv, index=False)
            print(f"[{method}] fold {k}: accuracy={acc:.3f} macro_f1={mf1:.3f} post-moult recall={per[1][2]:.3f} | "
                  f"organism hit {m['organism_hit_iou50']:.3f} exuviae hit {m['exuviae_hit_iou50']:.3f} "
                  f"both {m['both_hit_iou50']:.3f} | no detection {m['no_detection']} rescued {m['rescued']} "
                  f"({(time.time() - t0) / 60:.0f} min)", flush=True)

    met = pd.DataFrame(metrics)
    cols = ["accuracy", "macro_f1", "post_recall", "organism_hit_iou50", "exuviae_hit_iou50", "both_hit_iou50"]
    lines = ["# Detector benchmark (observation-grouped CV, inner validation for checkpoint selection)\n",
             "| Method | folds | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for meth, g in met.groupby("method"):
        cells = [f"{g[c].mean():.3f} ± {g[c].std(ddof=1):.3f}" if len(g) > 1 else f"{g[c].mean():.3f}" for c in cols]
        lines.append(f"| {meth} | {len(g)} | " + " | ".join(cells) + " |")
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"saved -> {RESULTS}")


if __name__ == "__main__":
    main()
