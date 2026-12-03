# app.py — MoultVision backend (RF-DETR + tiled rescue + hybrid geometry/appearance XGBoost + FastSAM)
#
# Stage pipeline = the final pipeline of the paper ("RF-DETR + hybrid classifier"),
# evaluated in scripts/pipeline/detector_benchmark.py (detection, rescue) and
# scripts/pipeline/hybrid_classifier_cv.py (variant hybrid_full):
#   1. RF-DETR on the whole image (confidence 0.35);
#   2. if it returns no organism AND no exuviae box -> the same detector on
#      900 px tiles (overlap 0.35) + the whole image at confidence 0.10, merged
#      by class-wise NMS (rescue);
#   3. most confident organism / exuviae box -> geometric features
#      + BioCLIP-2 P(post-moult) of the whole image, the organism crop and the
#      exuviae crop (-1 for a missing box) -> class-weighted XGBoost
#      (moulting vs post-moult), also for organism-only or exuviae-only evidence;
#   4. no box after both passes -> no stage (unresolved).
# Detection, filtering and features are copied from the evaluation scripts and
# MUST stay identical to them: scripts/eval/check_backend_parity.py verifies it
# image by image against the cross-validated predictions.
# Models: scripts/training/train_final_models.py --fold all.
# FastSAM masks are for visualisation only and never affect the stage.
import os, io, time, platform, math, base64
from typing import List, Optional

from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image, ImageStat
import numpy as np
import pandas as pd
import torch
import joblib

# ───────────────────────── Config ─────────────────────────
PORT             = int(os.getenv("PORT", 5001))
# default model folder: vision/models, resolved from this file (works from any working directory)
MODELS_DIR       = os.getenv("MODELS_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
STAGE_MODEL_PATH = os.getenv("STAGE_MODEL_PATH", os.path.join(MODELS_DIR, "stage_hybrid.pkl"))
# detector weights: DETECTOR_WEIGHTS, else the path stored in the stage bundle (relative to its folder)
DETECTOR_WEIGHTS = os.getenv("DETECTOR_WEIGHTS", "")
DETECTOR_TYPE    = os.getenv("DETECTOR_TYPE", "rfdetr")      # rfdetr | yolo | rtdetr
FASTSAM_WEIGHTS  = os.getenv("FASTSAM_WEIGHTS", os.path.join(MODELS_DIR, "FastSAM-x.pt"))

# Primary pass and rescue (same values as detector_benchmark.py)
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", 0.35))
IMG_SIZE       = int(os.getenv("IMG_SIZE", "1024"))          # ultralytics detectors and FastSAM only
IOU_CROSS_NMS  = float(os.getenv("IOU_CROSS_NMS", "0.50"))
RESCUE_ENABLED = os.getenv("RESCUE_ENABLED", "1").lower() in ("1", "true", "yes")
RESCUE_CONF    = float(os.getenv("RESCUE_CONF", 0.10))
RESCUE_OVERLAP = float(os.getenv("RESCUE_OVERLAP", 0.35))
RESCUE_SLICE   = int(os.getenv("RESCUE_SLICE", 900))
RESCUE_NMS     = 0.5

REQ_CUDA       = os.getenv("USE_CUDA", "auto").lower()
REQ_MPS        = os.getenv("USE_MPS",  "auto").lower()
DEBUG_FEATURES = os.getenv("DEBUG_FEATURES", "0").lower() in ("1", "true", "yes")

DEFAULT_CLASSES = ["moulting", "post-moult"]
VALID_TAXON_GROUPS = ["Chelicerata", "Crustacea", "Hexapoda", "Myriapoda"]
# taxon_id sent by both frontends (frontend/index.html, vision/frontend)
TAXON_ID_TO_GROUP = {0: "Crustacea", 1: "Hexapoda", 2: "Chelicerata", 3: "Myriapoda"}

# ───────────────────────── Device ─────────────────────────
def pick_device() -> str:
    """Pick best available device: CUDA → MPS → CPU."""
    if REQ_CUDA != "false" and torch.cuda.is_available():
        return "cuda"
    if REQ_MPS != "false" and platform.system() == "Darwin":
        try:
            if torch.backends.mps.is_available() and torch.backends.mps.is_built():
                return "mps"
        except Exception:
            pass
    return "cpu"

DEVICE = pick_device()

# ───────────────────────── App ─────────────────────────
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

# ───────────────────── Stage classifier bundle ─────────────────────
STAGE_OK, STAGE_ERR = False, None
stage_clf, STAGE_FEATURES, STAGE_CLASSES, PROBES, BUNDLE = None, [], DEFAULT_CLASSES, {}, {}
try:
    BUNDLE = joblib.load(STAGE_MODEL_PATH)
    if not isinstance(BUNDLE, dict) or "probes" not in BUNDLE:
        raise ValueError("expected a bundle saved by scripts/training/train_final_models.py "
                         "(older xgboost_*.pkl files are not compatible with this pipeline)")
    stage_clf = BUNDLE["model"]
    STAGE_FEATURES = list(BUNDLE["features"])
    STAGE_CLASSES = list(BUNDLE.get("classes", DEFAULT_CLASSES))
    PROBES = BUNDLE["probes"]
    STAGE_OK = True
except Exception as e:
    STAGE_ERR = f"Cannot load stage classifier: {e}"
STAGE_META = {k: BUNDLE[k] for k in ("fold", "trained", "train_images", "train_observations",
                                     "scale_pos_weight", "seed", "detector") if k in BUNDLE}
CROP_PAD = float(BUNDLE.get("crop_pad", 0.05))

def _detector_path():
    if DETECTOR_WEIGHTS:
        return DETECTOR_WEIGHTS
    p = str(BUNDLE.get("detector_weights", "rfdetr_final.pth"))
    return p if os.path.isabs(p) else os.path.join(os.path.dirname(os.path.abspath(STAGE_MODEL_PATH)), p)

MODEL_PATH = _detector_path()

# ───────────────────────── Detector ─────────────────────────
class Detector:
    """Same inference as Detector.raw / Detector.tiled in scripts/pipeline/detector_benchmark.py."""

    def __init__(self, kind, weights):
        self.kind = kind
        if kind == "rfdetr":
            from rfdetr import RFDETRBase
            self.model = RFDETRBase(pretrain_weights=str(weights), resolution=728)
            self.id_offset = None
        else:
            from ultralytics import YOLO, RTDETR
            self.model = RTDETR(str(weights)) if kind == "rtdetr" else YOLO(str(weights))
            try:
                self.model.to(DEVICE)
            except Exception:
                pass

    def raw(self, pil, conf):
        """list of (box xyxy, score, class_name) on a PIL image."""
        out = []
        if self.kind == "rfdetr":
            det = self.model.predict(pil, threshold=conf)
            ids = np.asarray(det.class_id).astype(int)
            if self.id_offset is None and len(ids):
                self.id_offset = 1 if ids.min() >= 1 and ids.max() >= 2 else 0
            for b, s, c in zip(det.xyxy, det.confidence, ids):
                c = c - (self.id_offset or 0)
                out.append(([float(v) for v in b], float(s), "exuviae" if c == 1 else "organism"))
            return out
        r = self.model.predict(pil, imgsz=IMG_SIZE, conf=conf, iou=0.45, device=DEVICE, verbose=False)[0]
        if r.boxes is not None:
            for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
                out.append(([float(v) for v in b], float(s), bucket(c, r.names)))
        return out

    def tiled(self, pil, conf, tile, overlap):
        W, H = pil.size
        step = max(1, int(tile * (1 - overlap)))
        xs = list(range(0, max(W - tile, 0) + 1, step)) or [0]
        ys = list(range(0, max(H - tile, 0) + 1, step)) or [0]
        if xs[-1] + tile < W:
            xs.append(max(W - tile, 0))
        if ys[-1] + tile < H:
            ys.append(max(H - tile, 0))
        dets = self.raw(pil, conf)
        for tx in xs:
            for ty in ys:
                crop = pil.crop((tx, ty, min(tx + tile, W), min(ty + tile, H)))
                for b, s, c in self.raw(crop, conf):
                    dets.append(([b[0] + tx, b[1] + ty, b[2] + tx, b[3] + ty], s, c))
        return nms_per_class(dets, RESCUE_NMS)


def nms_per_class(dets, thr):
    keep = []
    for c in {d[2] for d in dets}:
        cand = sorted([d for d in dets if d[2] == c], key=lambda d: -d[1])
        while cand:
            best = cand.pop(0)
            keep.append(best)
            cand = [d for d in cand if _iou_boxes(best[0], d[0]) <= thr]
    return keep


MODEL_OK, LOAD_ERR, detector = False, None, None
try:
    detector = Detector(DETECTOR_TYPE, MODEL_PATH)
    MODEL_OK = True
except Exception as e:
    LOAD_ERR = f"Cannot load detector {MODEL_PATH}: {e}"
RESCUE_OK = RESCUE_ENABLED and MODEL_OK

# ───────────────────── BioCLIP-2 (appearance features) ─────────────────────
BIO_OK, BIO_ERR, bio_model, bio_pre = False, None, None, None
if STAGE_OK:
    try:
        import open_clip
        bio_model, _, bio_pre = open_clip.create_model_and_transforms(BUNDLE.get("bioclip_model", "hf-hub:imageomics/bioclip-2"))
        bio_model = bio_model.to(DEVICE).eval()
        BIO_OK = True
    except Exception as e:
        BIO_ERR = f"Cannot load BioCLIP-2: {e}"

def bio_embed(pil):
    with torch.no_grad():
        e = bio_model.encode_image(bio_pre(pil).unsqueeze(0).to(DEVICE))
    return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()[0]

def crop_padded(pil, box):
    """Crop enlarged by CROP_PAD on each side (as Bio.crop_emb in hybrid_classifier_cv.py)."""
    x1, y1, x2, y2 = box
    pw, ph = CROP_PAD * (x2 - x1), CROP_PAD * (y2 - y1)
    return pil.crop((max(0, x1 - pw), max(0, y1 - ph), min(pil.width, x2 + pw), min(pil.height, y2 + ph)))

def probe_proba(name, emb):
    """P(post-moult) from a BioCLIP-2 probe; -1 if the box is missing or the probe could not be trained."""
    p = PROBES.get(name)
    if p is None or emb is None:
        return -1.0
    return float(p.predict_proba(emb[None, :])[0, 1])

def appearance(pil, box_o, box_e):
    return {
        "p_global": probe_proba("global", bio_embed(pil)),
        "p_org": probe_proba("organism", bio_embed(crop_padded(pil, box_o)) if box_o else None),
        "p_exu": probe_proba("exuviae", bio_embed(crop_padded(pil, box_e)) if box_e else None),
    }

# ───────────────────────── Utils ─────────────────────────
def _area(x1, y1, x2, y2):
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)

def _iou_boxes(b1, b2):
    """IoU between two [x1,y1,x2,y2] boxes."""
    if not b1 or not b2:
        return 0.0
    x1, y1, x2, y2 = b1
    X1, Y1, X2, Y2 = b2
    ix1, iy1, ix2, iy2 = max(x1, X1), max(y1, Y1), min(x2, X2), min(y2, Y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = _area(*b1) + _area(*b2) - inter + 1e-9
    return float(inter / union)

def _b64_png_from_mask(mask_bool: np.ndarray, color=(0, 153, 255, 115)) -> str:
    """Encode a boolean mask into a colored RGBA PNG (base64)."""
    h, w = mask_bool.shape
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[mask_bool] = np.array(color, dtype=np.uint8)
    from PIL import Image as _Image
    im = _Image.fromarray(arr, mode="RGBA")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")

def _mask_bbox(mask_bool: np.ndarray) -> Optional[List[float]]:
    """Get bounding box [x1,y1,x2,y2] of a boolean mask."""
    ys, xs = np.where(mask_bool)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x1, x2 = float(xs.min()), float(xs.max())
    y1, y2 = float(ys.min()), float(ys.max())
    return [x1, y1, x2 + 1.0, y2 + 1.0]

def _filter_cross_overlap(dets, thr=0.5):
    """Cross-class NMS: if an organism and an exuviae box overlap > thr, keep the more confident one."""
    orgs, exus = dets.get("organism", []), dets.get("exuviae", [])
    keep_orgs = [o for o in orgs if not any(_iou_boxes(o["box"], e["box"]) > thr and e["conf"] > o["conf"] for e in exus)]
    keep_exus = [e for e in exus if not any(_iou_boxes(e["box"], o["box"]) > thr and o["conf"] > e["conf"] for o in orgs)]
    dets["organism"], dets["exuviae"] = keep_orgs, keep_exus

def _best(dets):
    """Most confident organism / exuviae box (or None)."""
    best, best_conf = {"organism": None, "exuviae": None}, {"organism": -1.0, "exuviae": -1.0}
    for k in best:
        for d in dets[k]:
            if d["conf"] > best_conf[k]:
                best_conf[k], best[k] = d["conf"], d["box"]
    return best["organism"], best["exuviae"]

def _box_to_mask(box, h, w) -> np.ndarray:
    """Convert a single box into a boolean mask."""
    if not box:
        return np.zeros((h, w), dtype=bool)
    x1, y1, x2, y2 = map(int, [box[0], box[1], box[2], box[3]])
    x1 = max(0, min(x1, w)); x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h)); y2 = max(0, min(y2, h))
    if x2 <= x1 or y2 <= y1:
        return np.zeros((h, w), dtype=bool)
    m = np.zeros((h, w), dtype=bool)
    m[y1:y2, x1:x2] = True
    return m


def bucket(cls_id, names):
    """Map a class id to 'organism' or 'exuviae' (as in unified_classifier_eval.py)."""
    if isinstance(names, dict):
        label = names.get(int(cls_id), str(cls_id))
    elif names is not None:
        try:
            label = str(names[int(cls_id)])
        except Exception:
            label = str(cls_id)
    else:
        label = str(cls_id)
    return "exuviae" if "exuv" in label.lower() else "organism"

def to_classes(raw_dets):
    """(box, score, class) list -> {'organism': [...], 'exuviae': [...]} after cross-class filtering."""
    dets = {"organism": [], "exuviae": []}
    for b, s, c in raw_dets:
        dets[c].append({"box": b, "conf": s})
    _filter_cross_overlap(dets, IOU_CROSS_NMS)
    return dets

def taxon_group_from_id(taxon_id):
    try:
        if taxon_id is None or str(taxon_id).strip() == "":
            return None
        return TAXON_ID_TO_GROUP.get(int(taxon_id))
    except Exception:
        return None

def build_features(box_o, box_e, pil_img, taxon_group):
    """Identical to build_features() in scripts/pipeline/unified_classifier_eval.py:
    raw pixel coordinates (box top-left), exuviae height and centroid distance in
    pixels, organism mean G / gray on 0-255, -1 for features of a missing box,
    plus organism_detected / exuviae_detected flags."""
    f = {n: -1.0 for n in STAGE_FEATURES}
    f["organism_detected"] = 1.0 if box_o else 0.0
    f["exuviae_detected"] = 1.0 if box_e else 0.0
    if box_o:
        f["x_organism"], f["y_organism"] = box_o[0], box_o[1]
    if box_e:
        f["x_exuviae"], f["y_exuviae"], f["h_exuviae"] = box_e[0], box_e[1], box_e[3] - box_e[1]
    f["box_overlap"] = _iou_boxes(box_o, box_e) if (box_o and box_e) else 0.0
    if box_o and box_e:
        cx_o, cy_o = (box_o[0] + box_o[2]) / 2, (box_o[1] + box_o[3]) / 2
        cx_e, cy_e = (box_e[0] + box_e[2]) / 2, (box_e[1] + box_e[3]) / 2
        f["dist_centroids"] = math.hypot(cx_o - cx_e, cy_o - cy_e)
    try:
        if box_o and pil_img is not None:
            x1, y1, x2, y2 = [int(round(v)) for v in box_o]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(pil_img.width, x2), min(pil_img.height, y2)
            if x2 > x1 and y2 > y1:
                crop = pil_img.crop((x1, y1, x2, y2))
                f["org_mean_g"] = ImageStat.Stat(crop).mean[1]
                f["org_mean_gray"] = ImageStat.Stat(crop.convert("L")).mean[0]
    except Exception:
        pass
    for g in VALID_TAXON_GROUPS:
        f[f"taxon_group_{g}"] = 1.0 if taxon_group == g else 0.0
    return {k: (-1.0 if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))) else v) for k, v in f.items()}

def _safe(obj):
    """Convert numpy types to native Python types for JSON serialization."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray, list, tuple)):
        return [_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _safe(v) for k, v in obj.items()}
    return obj

# ───────────────────── FastSAM import+init ─────────────────────
def _import_fastsam():
    """Try multiple import paths for FastSAM."""
    try:
        from ultralytics import FastSAM
        return FastSAM, "ultralytics", None
    except Exception as e1:
        err1 = str(e1)
    try:
        from ultralytics.models.fastsam import FastSAM  # type: ignore
        return FastSAM, "ultralytics.models", None
    except Exception as e2:
        err2 = str(e2)
    try:
        from fastsam import FastSAM  # type: ignore
        return FastSAM, "fastsam", None
    except Exception as e3:
        err3 = str(e3)
    try:
        from FastSAM import FastSAM  # type: ignore
        return FastSAM, "FastSAM", None
    except Exception as e4:
        err4 = str(e4)
    return None, None, (
        f"import_error: ultralytics[{err1}] | ultralytics.models[{err2}] | "
        f"fastsam[{err3}] | FastSAM[{err4}]"
    )

FastSAM, _fs_src, _fs_err = _import_fastsam()
FASTSAM_AVAILABLE = FastSAM is not None

SEG_OK, SEG_ERR, fastsam_model = False, None, None
if FASTSAM_AVAILABLE:
    if os.path.exists(FASTSAM_WEIGHTS):
        try:
            fastsam_model = FastSAM(FASTSAM_WEIGHTS)
            SEG_OK = True
        except Exception as e:
            SEG_ERR = f"load_error: {e}"
    else:
        SEG_ERR = f"weights_not_found: {FASTSAM_WEIGHTS}"
else:
    SEG_ERR = _fs_err

# ───────────────────────── Routes ─────────────────────────
@app.get("/healthz")
def healthz():
    """Basic health check endpoint."""
    ok = MODEL_OK and STAGE_OK and BIO_OK
    return jsonify({
        "ok": ok,
        "device": DEVICE,
        "detector": DETECTOR_TYPE,
        "model": os.path.basename(MODEL_PATH),
        "model_loaded": MODEL_OK,
        "rescue_enabled": RESCUE_OK,
        "stage_model": os.path.basename(STAGE_MODEL_PATH),
        "stage_model_loaded": STAGE_OK,
        "stage_model_meta": _safe(STAGE_META),
        "bioclip_loaded": BIO_OK,
        "segmentation_loaded": SEG_OK,
        "seg_backend": _fs_src,
        "fastsam_weights": FASTSAM_WEIGHTS,
        "error": LOAD_ERR if not MODEL_OK else None,
        "stage_error": STAGE_ERR if not STAGE_OK else None,
        "bioclip_error": BIO_ERR if not BIO_OK else None,
        "seg_error": SEG_ERR if not SEG_OK else None
    }), (200 if ok else 500)

@app.post("/predict_image")
def predict_image():
    """Main endpoint: RF-DETR (+ tiled rescue) + hybrid stage classifier + optional FastSAM masks."""
    if not MODEL_OK:
        return jsonify({"ok": False, "error": LOAD_ERR or "detector not loaded"}), 500
    if "image" not in request.files:
        return jsonify({"ok": False, "error": "missing 'image' field"}), 400

    taxon_id = request.form.get("taxon_id")
    taxon_group = taxon_group_from_id(taxon_id)
    use_seg = request.form.get("use_seg", "0").lower() in ("1", "true", "yes")

    f = request.files["image"]
    if f.filename == "":
        return jsonify({"ok": False, "error": "empty filename"}), 400

    try:
        pil = Image.open(io.BytesIO(f.read())).convert("RGB")
        W, H = pil.size

        # ───────────── Detection: primary pass, then rescue only if empty ─────────────
        t0 = time.time()
        dets_by_cls = to_classes(detector.raw(pil, CONF_THRESHOLD))
        detection_pass = "standard"
        best_org, best_exu = _best(dets_by_cls)
        rescue_attempted = False
        if best_org is None and best_exu is None and RESCUE_OK:
            rescue_attempted = True
            dets_by_cls = to_classes(detector.tiled(pil, RESCUE_CONF, RESCUE_SLICE, RESCUE_OVERLAP))
            best_org, best_exu = _best(dets_by_cls)
            if best_org is not None or best_exu is not None:
                detection_pass = "tiled_rescue"
        infer_ms = int((time.time() - t0) * 1000)

        # ───────────── Stage: hybrid classifier on complete or partial evidence ─────────────
        stage_label, stage_confidence, stage_error, debug_feats, app_scores = None, None, None, None, None
        if best_org is None and best_exu is None:
            stage_rule = "no_detection"
        else:
            stage_rule = "classifier" if (best_org is not None and best_exu is not None) else (
                "classifier_organism_only" if best_org is not None else "classifier_exuviae_only")
            if detection_pass == "tiled_rescue":
                stage_rule += "_rescued"
            if STAGE_OK and BIO_OK:
                try:
                    feat = build_features(best_org, best_exu, pil, taxon_group)
                    app_scores = appearance(pil, best_org, best_exu)
                    feat.update(app_scores)
                    X = pd.DataFrame([[float(feat.get(n, -1.0)) for n in STAGE_FEATURES]], columns=STAGE_FEATURES)
                    proba = stage_clf.predict_proba(X)[0]
                    idx = int(np.argmax(proba))
                    stage_label = STAGE_CLASSES[idx]
                    stage_confidence = float(proba[idx])
                    if DEBUG_FEATURES:
                        debug_feats = {"ordered": list(zip(STAGE_FEATURES, X.iloc[0].tolist()))}
                except Exception as e:
                    stage_error = str(e)
            else:
                stage_error = STAGE_ERR or BIO_ERR

        # ───────────── Base detections for frontend ─────────────
        detections_out = []
        for cls_name in ("organism", "exuviae"):
            for d in dets_by_cls[cls_name]:
                detections_out.append({
                    "cls": cls_name,
                    "conf": float(d["conf"]),
                    "box": [float(x) for x in d["box"]],
                    "source": detection_pass,
                    "mask_png": None,
                    "quality": None
                })

        masks_out = None

        # ───────────── Optional: instance segmentation per detection ─────────────
        if use_seg and SEG_OK and fastsam_model and detections_out:
            try:
                fs_res = fastsam_model(
                    pil,
                    device=DEVICE,
                    retina_masks=True,
                    imgsz=IMG_SIZE,
                    verbose=False
                )
                if fs_res and hasattr(fs_res[0], "masks") and fs_res[0].masks is not None:
                    masks_np = fs_res[0].masks.data.cpu().numpy().astype(bool)  # (N,H,W)
                    Hh = masks_np.shape[1] if masks_np.size else H
                    Ww = masks_np.shape[2] if masks_np.size else W

                    # For each detection, pick best FastSAM mask by IoU and clamp to its box
                    det_masks = [None] * len(detections_out)
                    for idx, det in enumerate(detections_out):
                        box = det["box"]
                        best_iou, best_idx = -1.0, -1
                        for i in range(masks_np.shape[0]):
                            bb = _mask_bbox(masks_np[i])
                            if not bb:
                                continue
                            iou_m = _iou_boxes(box, bb)
                            if iou_m > best_iou:
                                best_iou, best_idx = iou_m, i
                        if best_idx >= 0 and best_iou >= 0.15:
                            box_mask = _box_to_mask(box, Hh, Ww)
                            det_masks[idx] = (masks_np[best_idx] & box_mask)

                    # If organism and exuviae masks overlap, organism "wins"
                    org_union = np.zeros((Hh, Ww), dtype=bool)
                    for idx, det in enumerate(detections_out):
                        if det_masks[idx] is not None and det["cls"] == "organism":
                            org_union |= det_masks[idx]
                    for idx, det in enumerate(detections_out):
                        if det_masks[idx] is not None and det["cls"] == "exuviae":
                            det_masks[idx] &= ~org_union

                    # Assign per-detection mask PNGs
                    for idx, det in enumerate(detections_out):
                        m = det_masks[idx]
                        if m is not None and m.any():
                            color = (255, 77, 77, 115) if det["cls"] == "organism" else (0, 153, 255, 115)
                            det["mask_png"] = _b64_png_from_mask(m, color=color)
                            det["quality"] = (
                                "High" if det["conf"] >= 0.7
                                else ("Medium" if det["conf"] >= 0.45 else "Low")
                            )
                        else:
                            det["quality"] = det.get("quality") or "NoMatch"

            except Exception as e:
                masks_out = masks_out or []
                masks_out.append({"error": f"segmentation_error: {str(e)[:120]}"})

        # ───────────── Final JSON response ─────────────
        out = {
            "ok": True,
            "model": os.path.basename(MODEL_PATH),
            "stage_model": os.path.basename(STAGE_MODEL_PATH),
            "device": DEVICE,
            "inference_ms": infer_ms,
            "image": {"width": int(W), "height": int(H)},
            "detections": _safe(detections_out),
            "best_boxes": {"organism": best_org, "exuviae": best_exu},
            "detection_pass": detection_pass,
            "rescue_attempted": rescue_attempted,
            "taxon_group": taxon_group,
            "use_seg": bool(use_seg),
            "segmentation_loaded": SEG_OK,
            "masks": masks_out,
            "stage": stage_label,
            "stage_confidence": stage_confidence,
            "appearance": _safe(app_scores),
            "class_labels": STAGE_CLASSES,
            "stage_rule": stage_rule,
        }
        if stage_error:
            out["stage_error"] = stage_error
        if DEBUG_FEATURES and debug_feats is not None:
            out["debug_features"] = _safe(debug_feats)

        return jsonify(out)

    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

# ───────────────────────── Main ─────────────────────────
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT)
