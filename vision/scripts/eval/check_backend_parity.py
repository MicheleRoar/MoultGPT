"""Check that the backend (vision/backend/app.py) reproduces the cross-validated final
pipeline (RF-DETR + hybrid classifier), image by image.

Uses the models of one fold (scripts/training/train_final_models.py --fold k: RF-DETR
weights of that fold + stage classifier trained on that fold's training images), sends
every held-out image of the fold through the backend's /predict_image route (Flask test
client, no server needed) and compares with the cross-validated outputs:
  * boxes with scripts/results/cv_detbench/fold_k_rfdetr.csv
  * stage and P(post-moult) with scripts/results/cv_hybrid/fold_k_hybrid_full__rfdetr.csv

Usage (from vision/):
    python scripts/training/train_final_models.py --fold 0 --device 0
    python scripts/eval/check_backend_parity.py --fold 0
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

VISION_DIR = Path(__file__).resolve().parents[2]
RESULTS = VISION_DIR / "scripts" / "results"
TAXON_GROUP_TO_ID = {"Crustacea": 0, "Hexapoda": 1, "Chelicerata": 2, "Myriapoda": 3}

ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--image_root", default=str(VISION_DIR / "data" / "inat_raw"))
ap.add_argument("--features_csv", default=str(VISION_DIR / "data" / "annotated_features.csv"))
ap.add_argument("--box_tol", type=float, default=1.0, help="max coordinate difference (px) to call two boxes identical")
args = ap.parse_args()

os.environ["STAGE_MODEL_PATH"] = str(VISION_DIR / "models" / f"fold_{args.fold}" / "stage_hybrid.pkl")
os.environ.pop("DETECTOR_WEIGHTS", None)  # use the fold's detector stored in the bundle
sys.path.insert(0, str(VISION_DIR / "backend"))
import app as backend  # noqa: E402

if not (backend.MODEL_OK and backend.STAGE_OK and backend.BIO_OK):
    sys.exit(f"backend not ready: detector={backend.LOAD_ERR} stage={backend.STAGE_ERR} bioclip={backend.BIO_ERR}")
print(f"detector: {backend.MODEL_PATH}\nstage model: {backend.STAGE_MODEL_PATH}\ndevice: {backend.DEVICE}")

hyb = pd.read_csv(RESULTS / "cv_hybrid" / f"fold_{args.fold}_hybrid_full__rfdetr.csv")
det = pd.read_csv(RESULTS / "cv_detbench" / f"fold_{args.fold}_rfdetr.csv")[["filename", "box_organism", "box_exuviae"]]
meta = pd.read_csv(args.features_csv)[["filename", "stage", "taxon_group"]].drop_duplicates("filename")
ev = hyb.merge(det, on="filename", how="left").merge(meta, on="filename", how="left")


def parse(v):
    return json.loads(v) if isinstance(v, str) and v.strip() not in ("", "null") else None


def same_box(a, b):
    if a is None or b is None:
        return a is None and b is None
    return max(abs(x - y) for x, y in zip(a, b)) <= args.box_tol


client = backend.app.test_client()
rows = []
for _, r in ev.iterrows():
    img = Path(args.image_root) / r["stage"] / r["filename"]
    with open(img, "rb") as fh:
        js = client.post("/predict_image", data={
            "image": (fh, r["filename"]),
            "taxon_id": str(TAXON_GROUP_TO_ID.get(r["taxon_group"], "")),
        }, content_type="multipart/form-data").get_json()
    bb = js.get("best_boxes") or {}
    stage = js.get("stage")
    p_backend = None
    if stage is not None and js.get("stage_confidence") is not None:
        p_backend = js["stage_confidence"] if stage == "post-moult" else 1 - js["stage_confidence"]
    rows.append({
        "filename": r["filename"], "true_stage": r["true_stage"],
        "cv_pred": r["pred_detector"] if pd.notna(r["pred_detector"]) else None, "backend_pred": stage,
        "cv_p_post": r["p_post_moult"], "backend_p_post": p_backend,
        "same_organism_box": same_box(parse(r["box_organism"]), bb.get("organism")),
        "same_exuviae_box": same_box(parse(r["box_exuviae"]), bb.get("exuviae")),
        "backend_rule": js.get("stage_rule"), "error": js.get("error") or js.get("stage_error"),
    })

out = pd.DataFrame(rows)
out["same_pred"] = out["cv_pred"].fillna("NONE") == out["backend_pred"].fillna("NONE")
dp = (out["cv_p_post"] - out["backend_p_post"].astype(float)).abs()
n = len(out)
print(f"\nfold {args.fold}: {n} images")
print(f"  identical organism box:   {out['same_organism_box'].sum()}/{n}")
print(f"  identical exuviae box:    {out['same_exuviae_box'].sum()}/{n}")
print(f"  identical stage:          {out['same_pred'].sum()}/{n}")
print(f"  max |P(post-moult) diff|: {np.nanmax(dp):.4f}  (median {np.nanmedian(dp):.4f})")
print(f"  backend accuracy:         {(out['true_stage'] == out['backend_pred']).mean():.3f} "
      f"(cross-validation: {(out['true_stage'] == out['cv_pred']).mean():.3f})")
diff = out[~(out["same_pred"] & out["same_organism_box"] & out["same_exuviae_box"])]
dst = RESULTS / f"backend_parity_fold{args.fold}.csv"
out.to_csv(dst, index=False)
if len(diff):
    print(f"\n{len(diff)} images differ (all rows saved -> {dst}):")
    print(diff.head(20).to_string(index=False))
else:
    print(f"\nall images identical (saved -> {dst})")
