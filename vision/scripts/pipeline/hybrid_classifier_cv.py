"""Hybrid stage classifier: detector geometry + BioCLIP-2 appearance, same folds and images.

The geometric pipeline (boxes -> XGBoost) and a whole-image BioCLIP-2 linear
probe reach similar macro-F1 on their own. This script tests, with variants
fixed before looking at results, whether the two sources are complementary.

Variants (all class-weighted, all trained only on each fold's training images):
  geometry        unified XGBoost on box features (= the pipeline; reference)
  bioclip_global  logistic regression on the whole-image BioCLIP-2 embedding
  hybrid_global   XGBoost on box features + P(post-moult) from the whole-image probe
  hybrid_full     hybrid_global + P(post-moult) from probes on the organism crop
                  and on the exuviae crop (-1 when that box is missing)

Stacking without leakage: the probe probabilities used as TRAINING features are
out-of-fold predictions from a 5-fold observation-grouped split inside the
fold's training images; at test time the probes are refit on all training
images. Training-time masking (organism-only / exuviae-only copies of every
training image) is the same as in unified_classifier_eval.py.

Boxes at test time come from a detector of the benchmark
(scripts/results/cv_detbench/fold_k_<detector>.csv, columns box_organism /
box_exuviae), or are the annotated boxes (--detectors oracle).

Each variant is also reported with an observation-level decision: the
post-moult probabilities of all test images of the same iNaturalist
observation are averaged and the decision is applied to each of its images
(suffix _obs). Image-level results remain the primary analysis.

Outputs: scripts/results/cv_hybrid/fold_k_<variant>__<detector>.csv and summary.md
(bootstrap_ci.py includes them as "<variant>__<detector>[hybrid]").

Usage (from vision/):
  python scripts/pipeline/hybrid_classifier_cv.py --detectors rtdetr,yolo11n,oracle --device 0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

VISION_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
ap = argparse.ArgumentParser()
ap.add_argument("--detectors", default="rtdetr,yolo11n,oracle")
ap.add_argument("--folds", default="0,1,2,3,4")
ap.add_argument("--device", default="0")
args = ap.parse_args()

_argv = sys.argv
sys.argv = [_argv[0], "--device", str(args.device)]
import unified_classifier_eval as uce  # noqa: E402  (features, masking, XGBoost parameters)
sys.argv = _argv
from xgboost import XGBClassifier  # noqa: E402

CV_DIR = VISION_DIR / "data" / "cv"
BENCH = VISION_DIR / "scripts" / "results" / "cv_detbench"
OUT = VISION_DIR / "scripts" / "results" / "cv_hybrid"
EMB_CACHE = VISION_DIR / "data" / "cv_imagecls" / "bioclip2_embeddings.npz"
CROP_CACHE = VISION_DIR / "data" / "cv_hybrid" / "bioclip2_crop_embeddings.npz"
CLASSES = ["moulting", "post-moult"]
SEED = 42
VARIANTS = ["geometry", "bioclip_global", "hybrid_global", "hybrid_full"]
EXTRA = {"geometry": [], "bioclip_global": None, "hybrid_global": ["p_global"],
         "hybrid_full": ["p_global", "p_org", "p_exu"]}


# ───────────────────────── BioCLIP embeddings (cached) ─────────────────────────
class Bio:
    def __init__(self):
        self.model = None
        self.glob = self._load(EMB_CACHE)
        self.crop = self._load(CROP_CACHE)
        self.new_glob = self.new_crop = False

    @staticmethod
    def _load(f):
        if f.exists():
            z = np.load(f, allow_pickle=True)
            return dict(zip(z["keys"].tolist(), z["emb"]))
        return {}

    def _init(self):
        if self.model is None:
            import open_clip
            import torch
            self.torch = torch
            self.dev = f"cuda:{args.device}" if str(args.device).isdigit() else args.device
            m, _, pre = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
            self.model, self.pre = m.to(self.dev).eval(), pre

    def _encode(self, pils):
        self._init()
        with self.torch.no_grad():
            e = self.model.encode_image(self.torch.stack([self.pre(p) for p in pils]).to(self.dev))
        return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()

    def global_emb(self, path):
        k = str(path)
        if k not in self.glob:
            with Image.open(path) as im:
                self.glob[k] = self._encode([im.convert("RGB")])[0]
            self.new_glob = True
        return self.glob[k]

    def crop_emb(self, path, box):
        if box is None:
            return None
        k = f"{path}|{','.join(str(int(round(v))) for v in box)}"
        if k not in self.crop:
            with Image.open(path) as im:
                pil = im.convert("RGB")
            x1, y1, x2, y2 = box
            pw, ph = 0.05 * (x2 - x1), 0.05 * (y2 - y1)
            c = pil.crop((max(0, x1 - pw), max(0, y1 - ph), min(pil.width, x2 + pw), min(pil.height, y2 + ph)))
            self.crop[k] = self._encode([c])[0]
            self.new_crop = True
        return self.crop[k]

    def save(self):
        for d, f, new in ((self.glob, EMB_CACHE, self.new_glob), (self.crop, CROP_CACHE, self.new_crop)):
            if new and d:
                f.parent.mkdir(parents=True, exist_ok=True)
                np.savez(f, keys=np.array(list(d.keys())), emb=np.stack(list(d.values())))


def probe():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000,
                                                              random_state=SEED))


def fit_predict_probe(X_tr, y_tr, X_te):
    """P(post-moult); rows with None are left as -1. Needs both classes in training."""
    ok_tr = [i for i, x in enumerate(X_tr) if x is not None]
    out = np.full(len(X_te), -1.0)
    if len(ok_tr) < 10 or len(set(y_tr[ok_tr])) < 2:
        return out
    m = probe().fit(np.stack([X_tr[i] for i in ok_tr]), y_tr[ok_tr])
    ok_te = [i for i, x in enumerate(X_te) if x is not None]
    if ok_te:
        out[ok_te] = m.predict_proba(np.stack([X_te[i] for i in ok_te]))[:, 1]
    return out


def oof_probe(X, y, groups):
    """out-of-fold P(post-moult) inside the training images (grouped by observation)."""
    out = np.full(len(X), -1.0)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, te in sgkf.split(np.zeros(len(y)), y, groups):
        out[te] = fit_predict_probe([X[i] for i in tr], y[tr], [X[i] for i in te])
    return out


# ───────────────────────── per fold ─────────────────────────
def img_path(r):
    return uce.IMAGE_ROOT / r["stage"] / r["filename"]


def load_boxes(det, k, test_rows):
    if det == "oracle":
        return {r["filename"]: (uce.gt_box(r, "organism"), uce.gt_box(r, "exuviae")) for _, r in test_rows.iterrows()}
    f = BENCH / f"fold_{k}_{det}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    if "box_organism" not in d.columns:
        print(f"!!! {f.name} has no box columns: re-run detector_benchmark.py for {det} (reuses trained weights)")
        return None
    def parse(v):  # "null" is read back by pandas as NaN
        return json.loads(v) if isinstance(v, str) and v.strip() not in ("", "null") else None
    return {r["filename"]: (parse(r["box_organism"]), parse(r["box_exuviae"])) for _, r in d.iterrows()}


def score_probs(y, p, obs=None):
    pred = np.where(p >= 0.5, "post-moult", "moulting")
    if obs is not None:  # observation-level decision
        mean = pd.Series(p).groupby(np.asarray(obs)).transform("mean").to_numpy()
        pred = np.where(mean >= 0.5, "post-moult", "moulting")
    return pred


def main():
    feats = pd.read_csv(uce.FEATURES_CSV)
    both = feats[(feats["has_organism_box"] == 1) & (feats["has_exuviae_box"] == 1)
                 & feats["stage"].isin(CLASSES)].copy()
    bio = Bio()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for k in [int(x) for x in args.folds.split(",")]:
        split = pd.read_csv(CV_DIR / f"fold_{k}" / "split.csv")
        rows = both.merge(split, on="observation_id")
        rows = rows[[img_path(r).exists() for _, r in rows.iterrows()]]
        tr = rows[rows["split"] == "train"].reset_index(drop=True)
        te = rows[rows["split"] == "val"].reset_index(drop=True)
        y_tr = np.array([CLASSES.index(s) for s in tr["stage"]])
        print(f"\n######## fold {k}: train={len(tr)} test={len(te)}", flush=True)

        # appearance features of the training images (ground-truth crops) and OOF probe probabilities
        G_tr = [bio.global_emb(img_path(r)) for _, r in tr.iterrows()]
        O_tr = [bio.crop_emb(img_path(r), uce.gt_box(r, "organism")) for _, r in tr.iterrows()]
        E_tr = [bio.crop_emb(img_path(r), uce.gt_box(r, "exuviae")) for _, r in tr.iterrows()]
        groups = tr["observation_id"].to_numpy()
        p_glob_tr, p_org_tr, p_exu_tr = oof_probe(G_tr, y_tr, groups), oof_probe(O_tr, y_tr, groups), oof_probe(E_tr, y_tr, groups)

        # training matrix with the same masking augmentation as unified_classifier_eval.py
        X_rows, y_rows = [], []
        for i, r in tr.iterrows():
            bo, be = uce.gt_box(r, "organism"), uce.gt_box(r, "exuviae")
            with Image.open(img_path(r)) as im:
                pil = im.convert("RGB")
            for mo, me in ((bo, be), (None, be), (bo, None)):
                f = uce.build_features(mo, me, pil, r["taxon_group"])
                f.update(p_global=p_glob_tr[i], p_org=p_org_tr[i] if mo else -1.0, p_exu=p_exu_tr[i] if me else -1.0)
                X_rows.append(f)
                y_rows.append(y_tr[i])
        X_all = pd.DataFrame(X_rows)
        y_all = np.array(y_rows)
        spw = int((y_all == 0).sum()) / max(int((y_all == 1).sum()), 1)
        models = {}
        for v, extra in EXTRA.items():
            if extra is None:
                continue
            cols = uce.TRAIN_FEATURES + extra
            models[v] = (cols, XGBClassifier(**{**uce.BEST_PARAMS, "scale_pos_weight": spw}).fit(X_all[cols], y_all))

        # probes refit on all training images, for the test images
        G_te = [bio.global_emb(img_path(r)) for _, r in te.iterrows()]
        p_glob_te = fit_predict_probe(G_tr, y_tr, G_te)

        for det in [d.strip() for d in args.detectors.split(",") if d.strip()]:
            boxes = load_boxes(det, k, te)
            if boxes is None:
                print(f"skip {det} fold {k}: no benchmark boxes", flush=True)
                continue
            BO = [boxes.get(r["filename"], (None, None))[0] for _, r in te.iterrows()]
            BE = [boxes.get(r["filename"], (None, None))[1] for _, r in te.iterrows()]
            p_org_te = fit_predict_probe(O_tr, y_tr, [bio.crop_emb(img_path(r), b) for (_, r), b in zip(te.iterrows(), BO)])
            p_exu_te = fit_predict_probe(E_tr, y_tr, [bio.crop_emb(img_path(r), b) for (_, r), b in zip(te.iterrows(), BE)])
            T = []
            for i, (_, r) in enumerate(te.iterrows()):
                with Image.open(img_path(r)) as im:
                    pil = im.convert("RGB")
                f = uce.build_features(BO[i], BE[i], pil, r["taxon_group"])
                f.update(p_global=p_glob_te[i], p_org=p_org_te[i], p_exu=p_exu_te[i])
                T.append(f)
            T = pd.DataFrame(T)
            none = np.array([(BO[i] is None and BE[i] is None) for i in range(len(te))])
            for v in VARIANTS:
                if v == "bioclip_global":
                    p = p_glob_te.copy()
                else:
                    cols, m = models[v]
                    p = m.predict_proba(T[cols])[:, 1]
                    p[none] = np.nan  # no detection at all: unresolved, as in the pipeline
                for agg in ("", "_obs"):
                    if v == "bioclip_global" and det != args.detectors.split(",")[0]:
                        continue  # detector-independent: write it once
                    pp = np.nan_to_num(p, nan=-1.0)
                    pred = score_probs(te["stage"].to_numpy(), np.where(pp < 0, 0.0, pp),
                                       te["observation_id"].to_numpy() if agg else None).astype(object)
                    pred[pp < 0] = None
                    name = f"{v}{agg}" if v == "bioclip_global" else f"{v}{agg}__{det}"
                    res = pd.DataFrame({"filename": te["filename"], "true_stage": te["stage"],
                                        "pred_detector": pred, "p_post_moult": p,
                                        "observation_id": te["observation_id"]})
                    res.to_csv(OUT / f"fold_{k}_{name}.csv", index=False)
                    acc, mf1, per = uce.score(res, "pred_detector")
                    summary.append({"fold": k, "condition": name, "n": len(res), "accuracy": acc,
                                    "macro_f1": mf1, "post_recall": per[1][2]})
                    print(f"{name:36s} fold {k}: accuracy={acc:.3f} macro_f1={mf1:.3f} post-moult recall={per[1][2]:.3f}",
                          flush=True)
        bio.save()

    s = pd.DataFrame(summary)
    s.to_csv(OUT / "summary.csv", index=False)
    lines = ["# Hybrid classifier (5-fold observation-grouped CV)\n", "| Condition | folds | Macro-F1 | Accuracy | Post-moult recall |",
             "|---|---|---|---|---|"]
    for c, g in s.groupby("condition"):
        lines.append(f"| {c} | {len(g)} | {g['macro_f1'].mean():.3f} ± {g['macro_f1'].std(ddof=1):.3f} | "
                     f"{g['accuracy'].mean():.3f} ± {g['accuracy'].std(ddof=1):.3f} | {g['post_recall'].mean():.3f} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
