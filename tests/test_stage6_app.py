"""Stage 6 test: app_logic.py (pure logic) and app.py (executed against a FAKE streamlit and FAKE models).

Proves: validation, error handling, wording, preprocessing parity and every branch of app.py run correctly.
Does NOT prove: real Streamlit rendering/versions, real TensorFlow model loading, or how the page looks. Do the manual checklist in
docs/TESTING_REPORT.md for that.   Run from the project root:   python tests/test_stage6_app.py
"""
import sys, os, io, json, runpy, tempfile, shutil, types, re
from pathlib import Path
from types import SimpleNamespace as NS
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from PIL import Image
from nbfakes import FakeModel, load_fake, ROOT
import app_logic as L
import preprocessing
from fake_streamlit import FakeSt, FakeUpload, StopApp, RerunApp

R = []
def check(name, cond, detail=""):
    R.append(bool(cond)); print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
def raises(exc, fn, needle=""):
    try: fn()
    except exc as e: return needle.lower() in str(e).lower(), str(e)[:100]
    except Exception as e: return False, f"wrong exception {type(e).__name__}: {e}"
    return False, "no exception"

class Fixed:
    """Model with fixed output probabilities."""
    def __init__(self, probs, shape=(None, 224, 224, 3)): self.p = np.array([probs], dtype="float64"); self.input_shape = shape; self.output_shape = (None, len(probs)); self.seen = None
    def predict(self, arr, verbose=0): self.seen = arr; return self.p

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
tmp = Path(tempfile.mkdtemp(prefix="stage6_"))
def make_bundle(d, model_name="ResNet50V2", classes=CLASSES, info_extra=None, manifest=None, pre=True, info=True):
    d = Path(d); d.mkdir(parents=True, exist_ok=True)
    (d / "best_model.keras").write_text(json.dumps({"name": model_name, "k": len(classes)}) + "\n" + "x" * 2000)
    (d / "class_names.json").write_text(json.dumps(classes))
    if pre: (d / "preprocessing_config.json").write_text(json.dumps({"img_size": [224, 224], "resize_mode": "squash"}))
    if info: (d / "best_model_info.json").write_text(json.dumps({"best_model": model_name, "classes": classes, "no_tumor_class": "notumor", "img_size": [224, 224],
              "test_metrics": {"accuracy": 0.9312, "f1_macro": 0.9288, "tumor_detection_recall": None}, "validation_metrics": {"f1_macro": 0.91},
              "images_per_split": {"train": 4000}, "created_utc": "2026-12-01 10:00:00Z", **(info_extra or {})}))
    if manifest: (d / "bundle_manifest.json").write_text(json.dumps(manifest))
    return d
def img_bytes(mode="L", size=(120, 100), fmt="PNG", noise=True):
    rng = np.random.default_rng(3); a = rng.integers(0, 255, (size[1], size[0]) if mode == "L" else (size[1], size[0], 3), dtype=np.uint8) if noise else np.full((size[1], size[0]) if mode == "L" else (size[1], size[0], 3), 128, dtype=np.uint8)
    b = io.BytesIO(); Image.fromarray(a, mode if mode != "RGB" else None).save(b, fmt); return b.getvalue()

# ================================================================= PART 1: app_logic
b = make_bundle(tmp / "ok", manifest={"versions": {"tensorflow": "2.19.0", "keras": "3.8.0"}})
bundle = L.load_bundle(b, lambda p: load_fake(p))
check("load_bundle: valid bundle loads with classes, size, resize mode, info", bundle["class_names"] == CLASSES and bundle["img_size"] == (224, 224) and bundle["resize_mode"] == "squash" and bundle["no_tumor"] == "notumor")
shutil.rmtree(tmp / "m1", ignore_errors=True); make_bundle(tmp / "m1"); (tmp / "m1" / "best_model.keras").unlink()
ok, d = raises(L.BundleError, lambda: L.load_bundle(tmp / "m1", load_fake), "best_model.keras"); check("missing model file -> BundleError with instructions", ok and "models_bundle.zip" in d, d)
ok, d = raises(L.BundleError, lambda: L.load_bundle(tmp / "nonexistent", load_fake), "not found"); check("missing models folder -> BundleError", ok, d)
make_bundle(tmp / "m2"); (tmp / "m2" / "class_names.json").write_text("{bad"); ok, d = raises(L.BundleError, lambda: L.load_bundle(tmp / "m2", load_fake), "not valid json"); check("corrupt class_names.json -> BundleError", ok, d)
make_bundle(tmp / "m3"); (tmp / "m3" / "class_names.json").write_text(json.dumps(["only"])); ok, d = raises(L.BundleError, lambda: L.load_bundle(tmp / "m3", load_fake), "at least two"); check("fewer than two classes -> BundleError", ok, d)
make_bundle(tmp / "m4"); (tmp / "m4" / "class_names.json").write_text(json.dumps(CLASSES[::-1])); ok, d = raises(L.BundleError, lambda: L.load_bundle(tmp / "m4", load_fake), "different classes"); check("class order differs between class_names.json and info -> BundleError", ok, d)
make_bundle(tmp / "m5", classes=CLASSES); ok, d = raises(L.BundleError, lambda: L.load_bundle(tmp / "m5", lambda p: FakeModel("x", nclasses=3)), "3 outputs"); check("model outputs != number of classes -> BundleError", ok, d)
def bad_shape(p): m = load_fake(p); m.input_shape = (None, 128, 128, 3); return m
ok, d = raises(L.BundleError, lambda: L.load_bundle(tmp / "m5", bad_shape), "expects"); check("model input size != preprocessing config -> BundleError", ok, d)
def boom(p): raise ValueError("unknown layer")
ok, d = raises(L.BundleError, lambda: L.load_bundle(tmp / "m5", boom), "tensorflow version"); check("loader failure -> friendly BundleError mentioning the TensorFlow version", ok, d)
make_bundle(tmp / "m6", pre=False, info=False); nb6 = L.load_bundle(tmp / "m6", load_fake)
check("missing preprocessing_config / info -> falls back to model input size and 'squash'", nb6["img_size"] == (224, 224) and nb6["resize_mode"] == "squash" and nb6["info"] == {})
check("version_warnings: same major.minor -> none", L.version_warnings({"versions": {"tensorflow": "2.19.0"}}, {"tensorflow": "2.19.3"}) == [])
w = L.version_warnings({"versions": {"tensorflow": "2.19.0", "keras": "3.8.0"}}, {"tensorflow": "2.15.1", "keras": "2.15.0"}); check("version_warnings: different versions -> one warning per library", len(w) == 2 and "2.15.1" in w[0] and "2.19.0" in w[0])
check("version_warnings: no manifest -> none", L.version_warnings({}, {"tensorflow": "2.15"}) == [])

ok, d = raises(L.UploadError, lambda: L.validate_upload("scan.gif", 100), "not a supported"); check("validate_upload: wrong extension rejected", ok, d)
ok, d = raises(L.UploadError, lambda: L.validate_upload("noextension", 100), "not a supported"); check("validate_upload: no extension rejected", ok, d)
ok, d = raises(L.UploadError, lambda: L.validate_upload("a.png", 20 * 1024 * 1024), "limit"); check("validate_upload: oversize rejected", ok, d)
ok, d = raises(L.UploadError, lambda: L.validate_upload("a.png", 0), "empty"); check("validate_upload: empty file rejected", ok, d)
L.validate_upload("Scan.JPEG", 5000); check("validate_upload: uppercase JPEG accepted", True)
ok, d = raises(L.UploadError, lambda: L.open_image(io.BytesIO(b"not an image at all")), "could not be read"); check("open_image: garbage bytes -> UploadError", ok, d)
ok, d = raises(L.UploadError, lambda: L.open_image(io.BytesIO(img_bytes()[:60])), "could not be read"); check("open_image: truncated PNG -> UploadError", ok, d)
ok, d = raises(L.UploadError, lambda: L.open_image(io.BytesIO(img_bytes(size=(30, 30)))), "only 30x30"); check("open_image: tiny image -> UploadError", ok, d)
im = L.open_image(io.BytesIO(img_bytes())); check("open_image: valid PNG opens", im.size == (120, 100))
check("image_warnings: grayscale noise -> none", L.image_warnings(Image.open(io.BytesIO(img_bytes()))) == [])
check("image_warnings: colour photo flagged", any("colour image" in w for w in L.image_warnings(Image.open(io.BytesIO(img_bytes("RGB"))))))
check("image_warnings: blank image flagged", any("uniform" in w for w in L.image_warnings(Image.open(io.BytesIO(img_bytes(noise=False))))))
check("image_warnings: very wide image flagged only in squash mode", any("stretched" in w for w in L.image_warnings(Image.new("L", (300, 100)), "squash")) and not any("stretched" in w for w in L.image_warnings(Image.new("L", (300, 100)), "pad")))

g = Image.fromarray(np.random.default_rng(9).integers(0, 255, (80, 100), dtype=np.uint8)); m = Fixed([0.05, 0.9, 0.03, 0.02])
p = L.predict_image(m, g, CLASSES, (224, 224), "squash")
check("predict_image: model input is exactly preprocess_pil output as float32 with batch dim", m.seen.shape == (1, 224, 224, 3) and m.seen.dtype == np.float32 and np.array_equal(m.seen[0], preprocessing.preprocess_pil(g, (224, 224), "squash").astype("float32")))
check("predict_image: label, confidence, ranking, margin", p.label == "meningioma" and abs(p.confidence - 0.9) < 1e-9 and p.ranking[0][0] == "meningioma" and p.ranking[1][0] == "glioma" and abs(p.margin - 0.85) < 1e-9 and not p.low_confidence and not p.close_call)
check("predict_image: probabilities keyed by class and sum to 1", abs(sum(p.probabilities.values()) - 1) < 1e-9 and set(p.probabilities) == set(CLASSES))
pl = L.predict_image(Fixed([0.4, 0.35, 0.15, 0.1]), g, CLASSES, (224, 224)); check("low confidence and close call flagged", pl.low_confidence and pl.close_call)
check("exactly at 70% is not 'low confidence'", not L.predict_image(Fixed([0.7, 0.1, 0.1, 0.1]), g, CLASSES, (224, 224)).low_confidence)
for label, bad in (("NaN output", [np.nan, 0.5, 0.25, 0.25]), ("wrong size output", [0.5, 0.5]), ("does not sum to 1", [0.9, 0.9, 0.9, 0.9])):
    ok, d = raises(L.PredictionError, lambda: L.predict_image(Fixed(bad), g, CLASSES, (224, 224)), "unexpected output"); check(f"predict_image: {label} -> PredictionError", ok, d)
class Crash:
    def predict(self, a, verbose=0): raise RuntimeError("GPU exploded")
ok, d = raises(L.PredictionError, lambda: L.predict_image(Crash(), g, CLASSES, (224, 224)), "failed while predicting"); check("predict_image: model crash -> PredictionError", ok, d)

check("pretty_class: no-tumor class and underscores", L.pretty_class("notumor", "notumor") == "No tumor" and L.pretty_class("brain_glioma_tumor") == "Brain glioma tumor" and L.pretty_class("pituitary") == "Pituitary")
notes = L.result_notes(pl, "notumor"); check("result_notes: low confidence warning and close-call info", [n[0] for n in notes] == ["warning", "info"] and "specialist" in notes[0][1] and "Glioma" in notes[1][1])
check("result_notes: confident result has no notes", L.result_notes(p) == [])
check("confidence is explained as NOT clinical correctness", "not** the chance that the result is clinically correct" in L.CONFIDENCE_EXPLANATION)
rows = dict(L.format_model_info({"best_model": "X", "test_metrics": {"accuracy": 0.93125, "f1_macro": None}, "img_size": [224, 224], "classes": ["a", "b"]}))
check("format_model_info: only stored values, formatted as percentages", rows["Test accuracy"] == "93.1%" and "Test macro F1" not in rows and rows["Image size"] == "224x224")
check("format_model_info: smoke-test models are flagged first", L.format_model_info({"best_model": "X", "quick_run": True})[0][0] == "WARNING")
check("format_model_info: empty info -> no rows", L.format_model_info({}) == [])

# ================================================================= PART 2: app.py against fake streamlit
tfm = types.ModuleType("tensorflow"); tfm.__version__ = "2.19.0"; tfm.keras = types.ModuleType("keras"); tfm.keras.__version__ = "3.8.0"
state = {"model": None}
tfm.keras.models = NS(load_model=lambda p, compile=False: state["model"] or load_fake(p))
sys.modules["tensorflow"] = tfm
def run_app(models_dir, upload=None, pressed=(), model=None, session=None):
    fake = FakeSt(upload, pressed); fake.session_state.update(session or {}); state["model"] = model
    sys.modules["streamlit"] = fake; os.environ["BRAIN_MRI_MODELS"] = str(models_dir); status = "finished"
    try: runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
    except StopApp: status = "stopped"
    except RerunApp: status = "rerun"
    return fake, status
def all_text(f): return "\n".join(f.texts())

f, s = run_app(tmp / "empty"); check("app: no model files -> friendly error and stop (no traceback)", s == "stopped" and any("Model files not found" in t for t in f.of("error")[0][0]) and "file_uploader" not in f.names())
f, s = run_app(b, model=Fixed([0.05, 0.9, 0.03, 0.02]))
check("app: valid bundle, no upload -> waits, shows disclaimer, sidebar and three tabs", s == "finished" and "Waiting for an image" in all_text(f) and "Not a medical device" in all_text(f).replace("not a medical device", "Not a medical device") and f.of("tabs")[0][0][0][0] == "Classify an image" and len(f.of("tabs")[0][0][0]) == 3)
check("app: model-info tab lists stored metrics", any("Test accuracy" in str(a) for a, k in f.of("table")) or "93.1%" in "".join(str(a) for a, k in f.of("table")))
f, s = run_app(b, FakeUpload("slice.png", img_bytes()), model=Fixed([0.05, 0.9, 0.03, 0.02]))
metrics = {a[0]: a[1] for a, k in f.of("metric")}
check("app: valid upload -> predicted class and confidence shown", metrics.get("Class the model favours") == "Meningioma" and metrics.get("Model confidence") == "90.0%", str(metrics))
bar = f.of("bar_chart")[0][0][0]
check("app: probability chart contains all classes", isinstance(bar, pd.DataFrame) and list(bar.index) == ["Glioma", "Meningioma", "No tumor", "Pituitary"] and abs(bar["Model confidence"].sum() - 1) < 1e-9)
check("app: confident result -> no low-confidence warning", not any("Low model confidence" in t for t in f.texts()))
check("app: image preview and reset button present", "image" in f.names() and ("button", ("Start a new prediction",)) in [(n, a) for n, a, k in f.calls])
txt = all_text(f)
check("app wording never claims a diagnosis", not re.search(r"you have|patient has|is diagnosed|diagnosis:|confirmed|diagnosed with", txt, re.I) and "not a diagnosis" in txt.lower())
check("app: confidence described as model confidence, not clinical probability", "Model confidence" in txt and "not** the chance" in txt)
f, s = run_app(b, FakeUpload("slice.png", img_bytes()), model=Fixed([0.4, 0.35, 0.15, 0.1]))
check("app: low confidence -> warning + close-call info", any("Low model confidence" in t for t in f.texts()) and any("Close call" in t for t in f.texts()))
f, s = run_app(b, FakeUpload("slice.png", img_bytes("RGB")), model=Fixed([0.05, 0.9, 0.03, 0.02]))
check("app: colour photo -> warning shown but result still given", any("colour image" in t for t in f.texts()) and "bar_chart" in f.names())
f, s = run_app(b, FakeUpload("bad.png", b"this is not an image"), model=Fixed([0.25] * 4))
check("app: invalid image -> friendly error, no prediction, no crash", s == "finished" and any("could not be read" in t for t in f.texts()) and "metric" not in f.names())
f, s = run_app(b, FakeUpload("notes.txt", b"hello"), model=Fixed([0.25] * 4)); check("app: wrong file type -> friendly error", any("not a supported file type" in t for t in f.texts()) and "metric" not in f.names())
big = FakeUpload("big.png", b"x"); big.size = 30 * 1024 * 1024; f, s = run_app(b, big, model=Fixed([0.25] * 4)); check("app: oversized file -> friendly error", any("limit" in t for t in f.texts()) and "metric" not in f.names())
class CrashModel(Fixed):
    def predict(self, arr, verbose=0): raise RuntimeError("boom")
f, s = run_app(b, FakeUpload("slice.png", img_bytes()), model=CrashModel([0.25] * 4)); check("app: model crash -> friendly error, no result", any("failed while predicting" in t for t in f.texts()) and "metric" not in f.names())
f, s = run_app(b, FakeUpload("slice.png", img_bytes()), model=Fixed([0.5, 0.5])); check("app: model with wrong output size -> stops with BundleError message", s == "stopped" and any("outputs" in t for t in f.texts()))
f, s = run_app(b, pressed=["Start a new prediction"], model=Fixed([0.25] * 4), session={"uploader_id": 3})
check("app: reset button changes the uploader key and reruns", s == "rerun" and f.session_state["uploader_id"] == 4)
f, s = run_app(b, model=Fixed([0.25] * 4)); check("app: uploader key starts at 0 and follows session state", f.of("file_uploader")[0][1]["key"] == "uploader_0")
mv = make_bundle(tmp / "ver", manifest={"versions": {"tensorflow": "2.12.0", "keras": "2.12.0"}}); f, s = run_app(mv, model=Fixed([0.25] * 4))
check("app: TensorFlow/Keras version mismatch -> warning shown, app still works", sum("model was saved with" in t for t in f.texts()) == 2 and s == "finished")
mq = make_bundle(tmp / "quick", info_extra={"quick_run": True}); f, s = run_app(mq, model=Fixed([0.25] * 4)); check("app: smoke-test model is clearly flagged in the model tab", any("smoke test" in str(a) for a, k in f.of("table")))
mp = make_bundle(tmp / "nopre", pre=False); f, s = run_app(mp, FakeUpload("slice.png", img_bytes()), model=Fixed([0.05, 0.9, 0.03, 0.02])); check("app: works without preprocessing_config.json (defaults)", "metric" in f.names())

# ================================================================= PART 3: static checks
src = open(ROOT / "app.py").read() + open(ROOT / "app_logic.py").read()
check("app does its own resizing nowhere (only the shared function)", ".resize(" not in src and "preprocess_pil" in open(ROOT / "app_logic.py").read())
check("app.py contains no diagnosis claims in source text", not re.search(r"diagnosed with|you have (a|an) ", src, re.I))
shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{sum(R)}/{len(R)} checks passed")