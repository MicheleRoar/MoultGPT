"""Check that the deployed backend (vision/backend/app.py) reproduces the
evaluated final pipeline, image by image.

Sends every validation image listed in the evaluation CSV through the
backend's /predict_image route (Flask test client, no server needed) and
compares the returned stage with pred_detector from the evaluation run.

Usage (from vision/):
    python scripts/eval/check_backend_parity.py \
        --eval_csv scripts/results/unified_classifier_eval_yolo_detect_GROUPED_SPLIT_standard_rescue.csv

Run it with the same environment variables the backend uses in production
(MODEL_PATH, STAGE_MODEL_PATH, ...); defaults point to vision/models/.
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

VISION_DIR = Path(__file__).resolve().parents[2]
TAXON_GROUP_TO_ID = {"Crustacea": 0, "Hexapoda": 1, "Chelicerata": 2, "Myriapoda": 3}

ap = argparse.ArgumentParser()
ap.add_argument("--eval_csv", required=True)
ap.add_argument("--features_csv", default=str(VISION_DIR / "data" / "annotated_features.csv"))
ap.add_argument("--image_root", default=str(VISION_DIR / "data" / "inat_raw"))
args = ap.parse_args()

os.environ.setdefault("MODEL_PATH", str(VISION_DIR / "models" / "yolo_detect_GROUPED_SPLIT.pt"))
os.environ.setdefault("STAGE_MODEL_PATH", str(VISION_DIR / "models" / "xgboost_unified_weighted.pkl"))
os.environ.setdefault("USE_CUDA", "false")  # evaluation ran on CPU (sahi --device default)
sys.path.insert(0, str(VISION_DIR / "backend"))
import app as backend  # noqa: E402

if not (backend.MODEL_OK and backend.STAGE_OK and backend.RESCUE_OK):
    sys.exit(f"backend not ready: yolo={backend.LOAD_ERR} stage={backend.STAGE_ERR} rescue={backend.RESCUE_ERR}")

ev = pd.read_csv(args.eval_csv)
meta = pd.read_csv(args.features_csv)[["filename", "stage", "taxon_group"]].drop_duplicates("filename")
ev = ev.merge(meta, on="filename", how="left")

client = backend.app.test_client()
rows = []
for _, r in ev.iterrows():
    img = Path(args.image_root) / r["stage"] / r["filename"]
    with open(img, "rb") as fh:
        resp = client.post("/predict_image", data={
            "image": (fh, r["filename"]),
            "taxon_id": str(TAXON_GROUP_TO_ID.get(r["taxon_group"], "")),
        }, content_type="multipart/form-data")
    js = resp.get_json()
    rows.append({
        "filename": r["filename"],
        "true_stage": r["true_stage"],
        "eval_pred": r["pred_detector"] if pd.notna(r["pred_detector"]) else None,
        "eval_branch": r["branch_detector"],
        "backend_pred": js.get("stage"),
        "backend_branch": js.get("stage_rule"),
    })

out = pd.DataFrame(rows)
out["same"] = out["eval_pred"].fillna("NONE") == out["backend_pred"].fillna("NONE")
acc = (out["true_stage"] == out["backend_pred"]).mean()
print(f"images: {len(out)}  identical predictions: {out['same'].sum()}/{len(out)}  backend accuracy: {acc:.3f}")
diff = out[~out["same"]]
if len(diff):
    print("\nDifferences:")
    print(diff.to_string(index=False))
    dst = VISION_DIR / "scripts" / "results" / "backend_parity_differences.csv"
    diff.to_csv(dst, index=False)
    print(f"\nsaved -> {dst}")
