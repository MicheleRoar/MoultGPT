# app.py — MoultVision backend (YOLO + conditional SAHI rescue + unified XGBoost + FastSAM)
#
# Stage pipeline = the final configuration evaluated in the paper (Section 5.2,
# Table 3, last row) and in scripts/pipeline/unified_classifier_eval.py with
# `--backend standard --rescue`:
#   1. standard whole-image YOLO inference (grouped-split detector);
#   2. if it returns no organism AND no exuviae box -> one SAHI tiled pass at
#      low confidence (rescue);
#   3. best organism / exuviae box -> features -> unified class-weighted
#      XGBoost (moulting vs post-moult), also for organism-only or
#      exuviae-only evidence;
#   4. no box after both passes -> no stage (unresolved).
# Feature computation, detection filtering and default thresholds are copied
# from unified_classifier_eval.py and MUST stay identical to it; otherwise the
# demo no longer runs the evaluated pipeline.
# FastSAM masks are for visualisation only and never affect the stage.
import os, io, time, platform, math, base64
from typing import List, Optional

from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image, ImageStat
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO
import joblib

# ───────────────────────── Config ─────────────────────────
PORT             = int(os.getenv("PORT", 5001))
MODEL_PATH       = os.getenv("MODEL_PATH", "./models/yolo_detect_GROUPED_SPLIT.pt")
STAGE_MODEL_PATH = os.getenv("STAGE_MODEL_PATH", "./models/xgboost_unified_weighted.pkl")
FASTSAM_WEIGHTS  = os.getenv("FASTSAM_WEIGHTS", "./models/FastSAM-x.pt")

# Primary pass (same defaults as unified_classifier_eval.py, standard backend)
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", 0.35))
IOU_THRESHOLD  = float(os.getenv("IOU_THRESHOLD", 0.45))
IMG_SIZE       = int(os.getenv("IMG_SIZE", "1024"))
IOU_CROSS_NMS  = float(os.getenv("IOU_CROSS_NMS", "0.50"))

# Rescue pass (paper Section 3.7: conf 0.10, overlap 0.35, slice 900)
RESCUE_ENABLED = os.getenv("RESCUE_ENABLED", "1").lower() in ("1", "true", "yes")
RESCUE_CONF    = float(os.getenv("RESCUE_CONF", 0.10))
RESCUE_OVERLAP = float(os.getenv("RESCUE_OVERLAP", 0.35))
RESCUE_SLICE   = int(os.getenv("RESCUE_SLICE", 900))

REQ_CUDA       = os.getenv("USE_CUDA", "auto").lower()
REQ_MPS        = os.getenv("USE_MPS",  "auto").lower()
DEBUG_FEATURES = os.getenv("DEBUG_FEATURES", "0").lower() in ("1", "true", "yes")

# Fallbacks, only used if the classifier bundle does not carry them
DEFAULT_FEATURES = [
    "box_overlap", "dist_centroids", "x_organism", "y_organism",
    "x_exuviae", "y_exuviae", "h_exuviae",
    "org_mean_g", "org_mean_gray",
    "taxon_group_Crustacea", "taxon_group_Hexapoda",
    "taxon_group_Chelicerata", "taxon_group_Myriapoda",
    "organism_detected", "exuviae_detected",
]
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
USE_AMP = DEVICE == "cuda"

# ───────────────────────── App ─────────────────────────
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

# ─────────────────────── YOLO load ───────────────────────
MODEL_OK, LOAD_ERR = False, None
try:
    yolo = YOLO(MODEL_PATH)
    try:
        yolo.to(DEVICE)
    except Exception:
        # On CPU-only environments this may fail, but the model still works
        pass
    MODEL_OK = True
except Exception as e:
    LOAD_ERR = str(e)

# ─────────────────────── SAHI rescue load ───────────────────────
RESCUE_OK, RESCUE_ERR, rescue_model = False, None, None
if RESCUE_ENABLED and MODEL_OK:
    try:
        from sahi import AutoDetectionModel
        from sahi.predict import get_sliced_prediction
        rescue_model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics", model_path=MODEL_PATH,
            confidence_threshold=RESCUE_CONF, device=DEVICE,
        )
        RESCUE_OK = True
    except Exception as e:
        RESCUE_ERR = f"Cannot load SAHI rescue: {e}"
elif not RESCUE_ENABLED:
    RESCUE_ERR = "disabled (RESCUE_ENABLED=0)"

# ───────────────────── Unified XGBoost load ─────────────────────
STAGE_OK, STAGE_ERR = False, None
stage_clf, STAGE_FEATURES, STAGE_CLASSES, STAGE_META = None, DEFAULT_FEATURES, DEFAULT_CLASSES, {}
try:
    bundle = joblib.load(STAGE_MODEL_PATH)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError("expected a bundle saved by unified_classifier_eval.py --save_model "
                         "(the old xgboost_stage.pkl is not compatible with this pipeline)")
    stage_clf = bundle["model"]
    STAGE_FEATURES = list(bundle.get("features", DEFAULT_FEATURES))
    STAGE_CLASSES = list(bundle.get("classes", DEFAULT_CLASSES))
    STAGE_META = {k: bundle[k] for k in ("scale_pos_weight", "seed", "train_n_base",
                                         "train_n_augmented", "detector") if k in bundle}
    STAGE_OK = True
except Exception as e:
    STAGE_ERR = f"Cannot load stage classifier: {e}"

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

# ───────────────────────── Warmup ─────────────────────────
def warmup():
    """Do a single dummy forward for faster first real inference."""
    if not MODEL_OK:
        return
    dummy = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    kw = dict(imgsz=IMG_SIZE, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD,
              device=DEVICE, verbose=False)
    if USE_AMP:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            yolo.predict(dummy, **kw)
    else:
        yolo.predict(dummy, **kw)

if MODEL_OK:
    warmup()

# ───────────────────────── Utils ─────────────────────────
def model_names(m):
    """Return YOLO class names from model (handles different layouts)."""
    if hasattr(m, "names") and m.names:
        return m.names
    if hasattr(m, "model") and hasattr(m.model, "names"):
        return m.model.names
    return None

def bucket(cls_id, names):
    """Map a YOLO class id to 'organism' or 'exuviae' (as in unified_classifier_eval.py)."""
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

def detect_standard(pil):
    """Primary pass: whole-image YOLO."""
    kw = dict(imgsz=IMG_SIZE, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD, device=DEVICE, verbose=False)
    if USE_AMP:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            r = yolo.predict(pil, **kw)[0]
    else:
        r = yolo.predict(pil, **kw)[0]
    names = model_names(yolo)
    dets = {"organism": [], "exuviae": []}
    if r.boxes is not None:
        for (x1, y1, x2, y2), c, p in zip(r.boxes.xyxy.cpu().numpy(),
                                          r.boxes.cls.cpu().numpy().astype(int),
                                          r.boxes.conf.cpu().numpy()):
            dets[bucket(c, names)].append({"box": [float(x1), float(y1), float(x2), float(y2)], "conf": float(p)})
    _filter_cross_overlap(dets, IOU_CROSS_NMS)
    return dets

def detect_rescue(pil):
    """Rescue pass: SAHI tiled inference at low confidence."""
    r = get_sliced_prediction(
        pil, rescue_model,
        slice_height=RESCUE_SLICE, slice_width=RESCUE_SLICE,
        overlap_height_ratio=RESCUE_OVERLAP, overlap_width_ratio=RESCUE_OVERLAP,
        verbose=0,
    )
    dets = {"organism": [], "exuviae": []}
    for p in r.object_prediction_list:
        name = "exuviae" if "exuv" in p.category.name.lower() else "organism"
        x1, y1, x2, y2 = p.bbox.to_xyxy()
        dets[name].append({"box": [float(x1), float(y1), float(x2), float(y2)], "conf": float(p.score.value)})
    _filter_cross_overlap(dets, IOU_CROSS_NMS)
    return dets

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

# ───────────────────────── Routes ─────────────────────────
@app.get("/healthz")
def healthz():
    """Basic health check endpoint."""
    return jsonify({
        "ok": MODEL_OK,
        "device": DEVICE,
        "model": os.path.basename(MODEL_PATH),
        "model_loaded": MODEL_OK,
        "rescue_loaded": RESCUE_OK,
        "stage_model": os.path.basename(STAGE_MODEL_PATH),
        "stage_model_loaded": STAGE_OK,
        "stage_model_meta": _safe(STAGE_META),
        "segmentation_loaded": SEG_OK,
        "seg_backend": _fs_src,
        "fastsam_weights": FASTSAM_WEIGHTS,
        "error": LOAD_ERR if not MODEL_OK else None,
        "rescue_error": RESCUE_ERR if not RESCUE_OK else None,
        "stage_error": STAGE_ERR if not STAGE_OK else None,
        "seg_error": SEG_ERR if not SEG_OK else None
    }), (200 if MODEL_OK else 500)

@app.post("/predict_image")
def predict_image():
    """Main endpoint: YOLO (+ SAHI rescue) + unified XGBoost stage + optional FastSAM masks."""
    if not MODEL_OK:
        return jsonify({"ok": False, "error": "YOLO not loaded"}), 500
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
        dets_by_cls = detect_standard(pil)
        detection_pass = "standard"
        best_org, best_exu = _best(dets_by_cls)
        rescue_attempted = False
        if best_org is None and best_exu is None and RESCUE_OK:
            rescue_attempted = True
            dets_by_cls = detect_rescue(pil)
            best_org, best_exu = _best(dets_by_cls)
            if best_org is not None or best_exu is not None:
                detection_pass = "sahi_rescue"
        infer_ms = int((time.time() - t0) * 1000)

        # ───────────── Stage: unified classifier on complete or partial evidence ─────────────
        stage_label, stage_confidence, stage_error, debug_feats = None, None, None, None
        if best_org is None and best_exu is None:
            stage_rule = "no_detection"
        else:
            stage_rule = "classifier" if (best_org is not None and best_exu is not None) else (
                "classifier_organism_only" if best_org is not None else "classifier_exuviae_only")
            if detection_pass == "sahi_rescue":
                stage_rule += "_rescued"
            if STAGE_OK:
                try:
                    feat = build_features(best_org, best_exu, pil, taxon_group)
                    X = pd.DataFrame([[float(feat.get(n, -1.0)) for n in STAGE_FEATURES]], columns=STAGE_FEATURES)
                    proba = stage_clf.predict_proba(X)[0]
                    idx = int(np.argmax(proba))
                    stage_label = STAGE_CLASSES[idx]
                    stage_confidence = float(proba[idx])
                    if DEBUG_FEATURES:
                        debug_feats = {"ordered": list(zip(STAGE_FEATURES, X.iloc[0].tolist()))}
                except Exception as e:
                    stage_error = str(e)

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
            "detection_pass": detection_pass,
            "rescue_attempted": rescue_attempted,
            "taxon_group": taxon_group,
            "use_seg": bool(use_seg),
            "segmentation_loaded": SEG_OK,
            "masks": masks_out,
            "stage": stage_label,
            "stage_confidence": stage_confidence,
            "class_labels": STAGE_CLASSES,
            "stage_rule": stage_rule,
        }
        if stage_error or not STAGE_OK:
            out["stage_error"] = (stage_error or "") + ("" if STAGE_OK else f" | {STAGE_ERR}")
        if DEBUG_FEATURES and debug_feats is not None:
            out["debug_features"] = _safe(debug_feats)

        return jsonify(out)

    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

# ───────────────────────── Main ─────────────────────────
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT)
