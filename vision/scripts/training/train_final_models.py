"""Train the models used by the vision backend (vision/backend/app.py).

Final pipeline of the paper: RF-DETR boxes -> geometric features + BioCLIP-2
appearance probabilities (whole image, organism crop, exuviae crop) -> class-weighted
XGBoost ("hybrid_full" in hybrid_classifier_cv.py).

The training code is imported from the evaluation scripts (detector_benchmark.py,
hybrid_classifier_cv.py, unified_classifier_eval.py), not copied, so the deployed
models are trained exactly as the cross-validated ones.

Modes:
  --fold k    models of fold k: the RF-DETR weights trained by detector_benchmark.py
              for that fold are reused, the stage classifier is trained on the fold's
              training images. Used by scripts/eval/check_backend_parity.py to verify
              that the backend reproduces the cross-validated predictions.
              Output: models/fold_k/stage_hybrid.pkl (+ detector path in the bundle)
  --fold all  deployed models, trained on all 610 observations: RF-DETR (1/7 of the
              observations held out for early stopping, as in the benchmark) and the
              stage classifier on all images with both boxes.
              Output: models/rfdetr_final.pth, models/stage_hybrid.pkl

Usage (from vision/):
  python scripts/training/train_final_models.py --fold 0 --device 0
  python scripts/training/train_final_models.py --fold all --device 0
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

VISION_DIR = Path(__file__).resolve().parents[2]
PIPE = VISION_DIR / "scripts" / "pipeline"
sys.path.insert(0, str(PIPE))

ap = argparse.ArgumentParser()
ap.add_argument("--fold", required=True, help="0-4 (parity check) or 'all' (deployed models)")
ap.add_argument("--device", default="0")
args = ap.parse_args()

# The evaluation scripts parse their own command line at import time.
_argv = sys.argv
sys.argv = [_argv[0], "--device", str(args.device)]
import unified_classifier_eval as uce  # noqa: E402
import hybrid_classifier_cv as hyb  # noqa: E402
import detector_benchmark as db  # noqa: E402
sys.argv = _argv
from xgboost import XGBClassifier  # noqa: E402

MODELS = VISION_DIR / "models"
FINAL_RUN = VISION_DIR / "scripts" / "training" / "runs" / "final" / "rfdetr"
FEATURES = uce.TRAIN_FEATURES + hyb.EXTRA["hybrid_full"]


def fit_probe(X, y):
    """Same fit as hyb.fit_predict_probe, returning the fitted probe (None if it cannot be fit)."""
    ok = [i for i, x in enumerate(X) if x is not None]
    if len(ok) < 10 or len(set(y[ok])) < 2:
        return None
    return hyb.probe().fit(np.stack([X[i] for i in ok]), y[ok])


def train_stage_classifier(tr, bio):
    """Identical to the per-fold training in hybrid_classifier_cv.main() for the hybrid_full variant."""
    tr = tr.reset_index(drop=True)
    y_tr = np.array([hyb.CLASSES.index(s) for s in tr["stage"]])
    G_tr = [bio.global_emb(hyb.img_path(r)) for _, r in tr.iterrows()]
    O_tr = [bio.crop_emb(hyb.img_path(r), uce.gt_box(r, "organism")) for _, r in tr.iterrows()]
    E_tr = [bio.crop_emb(hyb.img_path(r), uce.gt_box(r, "exuviae")) for _, r in tr.iterrows()]
    groups = tr["observation_id"].to_numpy()
    p_glob, p_org, p_exu = hyb.oof_probe(G_tr, y_tr, groups), hyb.oof_probe(O_tr, y_tr, groups), hyb.oof_probe(E_tr, y_tr, groups)

    X_rows, y_rows = [], []
    for i, r in tr.iterrows():
        bo, be = uce.gt_box(r, "organism"), uce.gt_box(r, "exuviae")
        with Image.open(hyb.img_path(r)) as im:
            pil = im.convert("RGB")
        for mo, me in ((bo, be), (None, be), (bo, None)):
            f = uce.build_features(mo, me, pil, r["taxon_group"])
            f.update(p_global=p_glob[i], p_org=p_org[i] if mo else -1.0, p_exu=p_exu[i] if me else -1.0)
            X_rows.append(f)
            y_rows.append(y_tr[i])
    X_all, y_all = pd.DataFrame(X_rows), np.array(y_rows)
    spw = int((y_all == 0).sum()) / max(int((y_all == 1).sum()), 1)
    clf = XGBClassifier(**{**uce.BEST_PARAMS, "scale_pos_weight": spw}).fit(X_all[FEATURES], y_all)

    probes = {"global": fit_probe(G_tr, y_tr), "organism": fit_probe(O_tr, y_tr), "exuviae": fit_probe(E_tr, y_tr)}
    return {
        "model": clf, "features": FEATURES, "classes": hyb.CLASSES, "probes": probes,
        "bioclip_model": "hf-hub:imageomics/bioclip-2", "crop_pad": 0.05,
        "scale_pos_weight": spw, "seed": hyb.SEED, "train_images": int(len(tr)),
        "train_observations": int(tr["observation_id"].nunique()), "train_rows_augmented": int(len(X_all)),
    }


def classifier_rows():
    feats = pd.read_csv(uce.FEATURES_CSV)
    both = feats[(feats["has_organism_box"] == 1) & (feats["has_exuviae_box"] == 1)
                 & feats["stage"].isin(hyb.CLASSES)].copy()
    return both


def main():
    both = classifier_rows()
    bio = hyb.Bio()
    t0 = time.time()

    if args.fold != "all":
        k = int(args.fold)
        split = pd.read_csv(hyb.CV_DIR / f"fold_{k}" / "split.csv")
        rows = both.merge(split, on="observation_id")
        rows = rows[[hyb.img_path(r).exists() for _, r in rows.iterrows()]]
        tr = rows[rows["split"] == "train"]
        done = db.RUNS / "rfdetr" / f"fold_{k}" / "DONE.json"
        if not done.exists():
            sys.exit(f"no RF-DETR weights for fold {k}: run detector_benchmark.py --methods rfdetr first")
        det_weights = json.loads(done.read_text())["weights"]
        bundle = train_stage_classifier(tr, bio)
        bundle.update(detector="rfdetr", detector_weights=str(det_weights), fold=k)
        out = MODELS / f"fold_{k}" / "stage_hybrid.pkl"
    else:
        # 1) RF-DETR on all observations, 1/7 held out for early stopping (as the inner validation of the benchmark)
        df = db.load_inat()
        obs = df.groupby("observation_id")["stage"].agg(lambda s: s.mode()[0]).reset_index()
        sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=hyb.SEED)
        _, iv = next(sgkf.split(obs, obs["stage"], obs["observation_id"]))
        role = {o: "train" for o in obs["observation_id"]}
        for o in obs.loc[iv, "observation_id"]:
            role[o] = "innerval"
        done = FINAL_RUN / "DONE.json"
        if done.exists():
            weights = Path(json.loads(done.read_text())["weights"])
            print(f"reusing {weights}", flush=True)
        else:
            coco = db.build_coco_dataset(df, role, db.BENCH_DATA / "rfdetr" / "final")
            weights, info = db.train_rfdetr(coco, FINAL_RUN)
            info.update(weights=str(weights), finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                        train_observations=int(sum(v == "train" for v in role.values())),
                        innerval_observations=int(sum(v == "innerval" for v in role.values())))
            done.write_text(json.dumps(info))
        MODELS.mkdir(parents=True, exist_ok=True)
        shutil.copy2(weights, MODELS / "rfdetr_final.pth")

        # 2) stage classifier on all images with both boxes
        tr = both[[hyb.img_path(r).exists() for _, r in both.iterrows()]]
        bundle = train_stage_classifier(tr, bio)
        bundle.update(detector="rfdetr", detector_weights="rfdetr_final.pth", fold="all")
        out = MODELS / "stage_hybrid.pkl"

    bio.save()
    out.parent.mkdir(parents=True, exist_ok=True)
    bundle["trained"] = time.strftime("%Y-%m-%d %H:%M:%S")
    joblib.dump(bundle, out)
    print(f"saved -> {out}  ({bundle['train_images']} images, {bundle['train_observations']} observations, "
          f"spw={bundle['scale_pos_weight']:.3f}, {(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
