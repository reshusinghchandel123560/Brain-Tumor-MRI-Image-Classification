"""Logic behind the Streamlit app, kept free of Streamlit so it can be tested without a browser.

Responsibilities: validate and open uploads, load and validate the model bundle, predict with the SAME preprocessing used in training,
and turn the result into careful wording. The app never claims to diagnose: it reports which class the model favours and how strongly.
"""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from preprocessing import preprocess_pil

LOW_CONFIDENCE = 0.70          # below this the app asks for specialist review
CLOSE_MARGIN = 0.15            # gap between the top two classes below this is flagged as a close call
MAX_FILE_MB = 15
MIN_SIDE = 64                  # pixels
ALLOWED_EXTENSIONS = ("jpg", "jpeg", "png")
REQUIRED_FILES = ("best_model.keras", "class_names.json")


class BundleError(Exception):
    """The model files are missing or inconsistent."""


class UploadError(Exception):
    """The uploaded file cannot be used. The message is written for the user."""


class PredictionError(Exception):
    """The model returned something unusable."""


# ----------------------------------------------------------------------------- model bundle
def load_bundle(model_dir, loader):
    """Load model + metadata from `model_dir`. `loader(path)` returns the model (tf.keras.models.load_model in the app)."""
    model_dir = Path(model_dir)
    missing = [f for f in REQUIRED_FILES if not (model_dir / f).is_file()]
    if missing:
        raise BundleError("Model files not found: " + ", ".join(missing) + ". Run the notebook, then unzip models_bundle.zip into the models/ folder.")

    def read_json(name, required):
        p = model_dir / name
        if not p.is_file():
            return None
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError as e:
            if required:
                raise BundleError(f"{name} is not valid JSON ({e}).")
            return None

    class_names = read_json("class_names.json", True)
    if not isinstance(class_names, list) or len(class_names) < 2 or not all(isinstance(c, str) and c for c in class_names):
        raise BundleError("class_names.json must be a list of at least two class names.")
    info, pre, manifest = read_json("best_model_info.json", False) or {}, read_json("preprocessing_config.json", False) or {}, read_json("bundle_manifest.json", False) or {}
    if info.get("classes") not in (None, class_names):
        raise BundleError("best_model_info.json and class_names.json list different classes. The bundle is inconsistent.")
    try:
        model = loader(str(model_dir / "best_model.keras"))
    except Exception as e:
        raise BundleError(f"best_model.keras could not be loaded ({type(e).__name__}). Usually the TensorFlow version differs from the one used for training; see bundle_manifest.json.") from e
    img_size = tuple(pre.get("img_size") or info.get("img_size") or (model.input_shape[1], model.input_shape[2]))
    if tuple(model.input_shape[1:3]) != img_size:
        raise BundleError(f"The model expects {tuple(model.input_shape[1:3])} images but the preprocessing config says {img_size}.")
    if model.output_shape[-1] != len(class_names):
        raise BundleError(f"The model has {model.output_shape[-1]} outputs but class_names.json lists {len(class_names)} classes.")
    return {"model": model, "class_names": class_names, "img_size": img_size, "resize_mode": pre.get("resize_mode", "squash"),
            "info": info, "manifest": manifest, "no_tumor": info.get("no_tumor_class")}


def version_warnings(manifest, runtime):
    """Warn (never fail) if the libraries differ from the ones used when the models were saved."""
    out, saved = [], (manifest or {}).get("versions", {})
    for lib in ("tensorflow", "keras"):
        a, b = str(saved.get(lib, "")), str(runtime.get(lib, ""))
        if a and b and a.split(".")[:2] != b.split(".")[:2]:
            out.append(f"{lib} {b} is running, but the model was saved with {lib} {a}. Predictions may differ or loading may fail.")
    return out


# ----------------------------------------------------------------------------- uploads
def validate_upload(name, size_bytes):
    ext = (name or "").rsplit(".", 1)[-1].lower() if "." in (name or "") else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise UploadError(f"'{name}' is not a supported file type. Please upload a {' / '.join(e.upper() for e in ALLOWED_EXTENSIONS)} image.")
    if size_bytes > MAX_FILE_MB * 1024 * 1024:
        raise UploadError(f"The file is {size_bytes / 1e6:.1f} MB. The limit is {MAX_FILE_MB} MB.")
    if size_bytes == 0:
        raise UploadError("The file is empty.")


def open_image(file_obj):
    try:
        img = Image.open(file_obj)
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError, SyntaxError):
        raise UploadError("This file could not be read as an image. It may be damaged or not a real JPG/PNG file.") from None
    if min(img.size) < MIN_SIDE:
        raise UploadError(f"The image is only {img.size[0]}x{img.size[1]} pixels. At least {MIN_SIDE} pixels on each side are needed.")
    return img


def image_warnings(img, resize_mode="squash"):
    """Simple heuristics. They cannot prove an image is a brain MRI; they only catch obvious mismatches."""
    out, rgb = [], np.asarray(img.convert("RGB"), dtype="float32")
    if float(np.abs(rgb[..., 0] - rgb[..., 1]).mean() + np.abs(rgb[..., 1] - rgb[..., 2]).mean()) > 12:
        out.append("This looks like a colour image. Brain MRI scans are normally grayscale, so the result may be meaningless.")
    if float(rgb.mean(axis=2).std()) < 5:
        out.append("The image is almost uniform (nearly blank). The result is not reliable.")
    w, h = img.size
    if resize_mode == "squash" and max(w, h) / min(w, h) > 1.4:
        out.append("The image is far from square and will be stretched to a square before analysis.")
    return out


# ----------------------------------------------------------------------------- prediction
@dataclass
class Prediction:
    label: str
    confidence: float
    probabilities: dict
    ranking: list = field(default_factory=list)      # [(class, probability)] best first
    margin: float = 0.0                               # top-1 minus top-2
    low_confidence: bool = False
    close_call: bool = False


def predict_image(model, img, class_names, img_size, resize_mode="squash"):
    arr = np.expand_dims(preprocess_pil(img, img_size, resize_mode).astype("float32"), 0)     # 0-255; scaling happens inside the model
    try:
        probs = np.asarray(model.predict(arr, verbose=0), dtype="float64")
    except Exception as e:
        raise PredictionError(f"The model failed while predicting ({type(e).__name__}).") from e
    if probs.shape != (1, len(class_names)) or not np.isfinite(probs).all() or abs(probs.sum() - 1) > 1e-2:
        raise PredictionError("The model returned an unexpected output, so no result is shown.")
    p = probs[0] / probs[0].sum()
    ranking = sorted(zip(class_names, p.tolist()), key=lambda x: -x[1])
    margin = ranking[0][1] - ranking[1][1]
    return Prediction(label=ranking[0][0], confidence=ranking[0][1], probabilities=dict(zip(class_names, p.tolist())), ranking=ranking, margin=margin,
                      low_confidence=ranking[0][1] < LOW_CONFIDENCE, close_call=margin < CLOSE_MARGIN)


# ----------------------------------------------------------------------------- wording
def pretty_class(name, no_tumor=None):
    if no_tumor is not None and name == no_tumor:
        return "No tumor"
    return re.sub(r"[_\-]+", " ", name).strip().capitalize()


def result_notes(pred, no_tumor=None):
    """(level, text) messages. Level is 'warning' or 'info'. Wording never claims a diagnosis."""
    notes = []
    if pred.low_confidence:
        notes.append(("warning", f"Low model confidence ({pred.confidence:.0%}, below {LOW_CONFIDENCE:.0%}). Treat this result as unreliable and have the scan reviewed by a specialist."))
    if pred.close_call:
        (a, pa), (b, pb) = pred.ranking[0], pred.ranking[1]
        notes.append(("info", f"Close call: the model scores {pretty_class(a, no_tumor)} ({pa:.0%}) and {pretty_class(b, no_tumor)} ({pb:.0%}) almost equally."))
    return notes


CONFIDENCE_EXPLANATION = ("Model confidence is how strongly the model favours one class compared with the others, as a percentage. "
                          "It is **not** the chance that the result is clinically correct. A model can be confidently wrong, especially on images unlike its training data.")


def format_model_info(info):
    """Rows for the 'About the model' panel, only from values stored in best_model_info.json."""
    rows = []
    def add(label, value):
        if value is not None and value != "":
            rows.append((label, value))
    add("Model", info.get("best_model"))
    tm, vm = info.get("test_metrics") or {}, info.get("validation_metrics") or {}
    for key, label in (("accuracy", "Test accuracy"), ("f1_macro", "Test macro F1"), ("recall_macro", "Test macro recall"), ("tumor_detection_recall", "Tumor detection recall (test)")):
        if tm.get(key) is not None:
            add(label, f"{float(tm[key]):.1%}")
    if vm.get("f1_macro") is not None:
        add("Validation macro F1", f"{float(vm['f1_macro']):.1%}")
    add("Image size", "x".join(map(str, info["img_size"])) if info.get("img_size") else None)
    add("Classes", ", ".join(info["classes"]) if info.get("classes") else None)
    add("Trained images", info.get("images_per_split", {}).get("train") if info.get("images_per_split") else None)
    add("Created (UTC)", info.get("created_utc"))
    if info.get("quick_run"):
        rows.insert(0, ("WARNING", "This model comes from a smoke test (QUICK_RUN). Its results are meaningless."))
    return rows
