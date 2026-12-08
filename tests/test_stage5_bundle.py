"""Stage 5 test: model bundle (files, metadata, verification, manifest, zip) using FAKE models and SYNTHETIC data.

Proves: the notebook writes a clean models/ folder, the verification step catches broken bundles (changed predictions, wrong input
shape, corrupt or missing file, class-order mismatch), checksums are right, the zip matches, and metadata is strict JSON.
Does NOT prove that real Keras 3 saves/reloads real models identically: that is checked by the same cell on Colab.
Run from the project root:   python tests/test_stage5_bundle.py
"""
import sys, os, json, shutil, tempfile, hashlib, zipfile, contextlib, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbfakes import *

R = []
def check(name, cond, detail=""):
    R.append(bool(cond)); print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
def strict_json(path):
    def boom(c): raise ValueError(f"non-standard JSON constant {c}")
    return json.loads(Path(path).read_text(), parse_constant=boom)

# ================================================================= PART 1: pure helpers
ns = {"display": print, "__name__": "__main__"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(cell("# Import Libraries"), ns); exec(cell("# Pure-Python helpers"), ns); exec(cell("# Bundle helpers (pure Python"), ns)
F = ns; td = Path(tempfile.mkdtemp(prefix="s5pure_")); names = ["glioma", "meningioma", "notumor", "pituitary"]
(td / "x.bin").write_bytes(b"hello brain" * 1000)
check("file_sha256 equals hashlib", F["file_sha256"](td / "x.bin") == hashlib.sha256(b"hello brain" * 1000).hexdigest())

def make_bundle(d, trained=("Custom CNN", "MobileNetV2", "ResNet50V2", "EfficientNetB0")):
    d.mkdir(exist_ok=True)
    for f in ["best_model.keras"] + [F["MODEL_FILES"][n] + ".keras" for n in trained]: (d / f).write_bytes(b"model")
    (d / "class_names.json").write_text(json.dumps(names)); (d / "preprocessing_config.json").write_text(json.dumps({"img_size": [224, 224], "resize_mode": "squash"}))
    (d / "best_model_info.json").write_text(json.dumps({"best_model": "x", "model_file": "best_model.keras", "classes": names, "img_size": [224, 224], "resize_mode": "squash", "preprocessing": {}}))
b = td / "b"; make_bundle(b)
pr, wa = F["check_bundle_files"](b, names, ["Custom CNN", "MobileNetV2", "ResNet50V2", "EfficientNetB0"])
check("complete bundle: no problems, no warnings", pr == [] and wa == [], str(pr))
(b / "best_model.keras").unlink(); pr, _ = F["check_bundle_files"](b, names, ["Custom CNN", "MobileNetV2", "ResNet50V2", "EfficientNetB0"])
check("missing best_model.keras is reported", pr == ["missing file: best_model.keras"], str(pr)); (b / "best_model.keras").write_bytes(b"")
pr, _ = F["check_bundle_files"](b, names, ["Custom CNN", "MobileNetV2", "ResNet50V2", "EfficientNetB0"]); check("empty file is reported", any("empty file" in p for p in pr))
(b / "best_model.keras").write_bytes(b"m"); (b / "class_names.json").write_text(json.dumps(names[::-1]))
pr, _ = F["check_bundle_files"](b, names, ["Custom CNN", "MobileNetV2", "ResNet50V2", "EfficientNetB0"]); check("swapped class order is reported", any("class_names.json order" in p for p in pr))
(b / "class_names.json").write_text("not json"); pr, _ = F["check_bundle_files"](b, names, ["Custom CNN"]); check("unreadable JSON is reported", any("cannot be read" in p for p in pr))
(b / "class_names.json").write_text(json.dumps(names)); (b / "best_model_info.json").write_text(json.dumps({"best_model": "x"}))
pr, _ = F["check_bundle_files"](b, names, ["Custom CNN"]); check("incomplete best_model_info.json is reported", any("lacks 'classes'" in p for p in pr) and any("lacks 'img_size'" in p for p in pr))
make_bundle(td / "c", trained=("Custom CNN", "MobileNetV2")); pr, wa = F["check_bundle_files"](td / "c", names, ["Custom CNN", "MobileNetV2"])
check("bundle with only two models: ok but warns that two are missing", pr == [] and len(wa) == 1 and "ResNet50V2" in wa[0] and "EfficientNetB0" in wa[0])
sr = F["size_report"]({"a": 10_000_000, "b": 60_000_000, "c": 150_000_000})
check("size report: ok / large / too big for GitHub", sr["a"]["GitHub"] == "ok" and "warns" in sr["b"]["GitHub"] and "TOO BIG" in sr["c"]["GitHub"] and sr["c"]["MB"] == 150.0)
check("suggest_pins matches the training versions", F["suggest_pins"]({"tensorflow": "2.19.0", "numpy": "2.1.3", "pillow": "11.0.0"}) == ["tensorflow-cpu==2.19.0", "numpy==2.1.3", "pillow==11.0.0"])

# ================================================================= PART 2: full pipeline with fake models
tmp = Path(tempfile.mkdtemp(prefix="stage5_")); CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
data = tmp / "ds"; build_dataset(data, CLASSES)
out = tmp / "out"; ns = fresh_env(data, out)
with contextlib.redirect_stdout(io.StringIO()): pass
run_cells(ns, TRAIN, start="# Pure-Python helpers"); run_cells(ns, EVAL)
blogs = run_cells(ns, BUNDLE)
mdir = out / "models"
expected = {"best_model.keras", "class_names.json", "best_model_info.json", "preprocessing_config.json", "bundle_manifest.json",
            "custom_cnn.keras", "mobilenetv2.keras", "resnet50v2.keras", "efficientnetb0.keras"}
check("models/ holds exactly the required bundle (no checkpoints, no clutter)", {p.name for p in mdir.iterdir()} == expected, str(sorted({p.name for p in mdir.iterdir()} ^ expected)))
check("class_names.json equals the notebook's class order", json.load(open(mdir / "class_names.json")) == CLASSES == ns["class_names"])
info = strict_json(mdir / "best_model_info.json")
check("best_model_info.json: model, file, class mapping, shapes, versions of metadata", info["best_model"] == "ResNet50V2" and info["model_file"] == "best_model.keras" and info["class_to_index"] == {c: i for i, c in enumerate(CLASSES)} and info["input_shape"] == [None, 224, 224, 3])
check("best_model_info.json: validation AND test metrics, training info, split sizes", {"accuracy", "f1_macro", "tumor_detection_recall"} <= set(info["validation_metrics"]) and {"accuracy", "f1_macro"} <= set(info["test_metrics"]) and info["training"]["epochs_run"] >= 1 and sum(info["images_per_split"].values()) == len(ns["df"]))
check("best_model_info.json test accuracy equals the comparison table", abs(info["test_metrics"]["accuracy"] - round(float(ns["results_df"].loc["ResNet50V2", "Accuracy"]), 4)) < 1e-9)
pre = strict_json(mdir / "preprocessing_config.json"); check("preprocessing_config.json in models/ with size, mode and per-model scaling", pre["img_size"] == [224, 224] and pre["resize_mode"] == "squash" and "scaling_inside_model" in pre)
man = strict_json(mdir / "bundle_manifest.json")
check("manifest lists every other file with correct size and SHA-256", set(man["files"]) == expected - {"bundle_manifest.json"} and all(v["sha256"] == hashlib.sha256((mdir / f).read_bytes()).hexdigest() and v["bytes"] == (mdir / f).stat().st_size for f, v in man["files"].items()))
check("manifest records library versions and class order", {"python", "tensorflow", "keras", "numpy", "pillow"} <= set(man["versions"]) and man["class_names"] == CLASSES and man["suggested_requirements"][0] == "tensorflow-cpu==stub-2.99")
check("requirements_pins.txt written", (out / "requirements_pins.txt").read_text().splitlines()[0] == "tensorflow-cpu==stub-2.99")
zf = zipfile.ZipFile(out / "models_bundle.zip"); check("zip contains exactly the models/ files with identical content", set(zf.namelist()) == expected and all(hashlib.sha256(zf.read(n)).hexdigest() == hashlib.sha256((mdir / n).read_bytes()).hexdigest() for n in zf.namelist() if n != "bundle_manifest.json"))
vlog = next(v for k, v in blogs.items() if k.startswith("# Reload every saved model file"))
check("verification reports success", "Bundle verified: 5 model files reload from disk and match" in vlog, vlog.strip()[:80])
check("size table printed", "GitHub" in next(v for k, v in blogs.items() if k.startswith("# Manifest")))

# ---- tamper tests: the verification must FAIL loudly
backup = tmp / "backup"; shutil.copytree(mdir, backup)
def restore():
    shutil.rmtree(mdir); shutil.copytree(backup, mdir)
    ns["keras"].models.load_model = lambda p, compile=False: load_fake(p)
def expect_failure(label, needle, setup):
    setup()
    try:
        with contextlib.redirect_stdout(io.StringIO()): exec(cell("# Reload every saved model file"), ns)
        ok, det = False, "verification passed although the bundle was broken"
    except RuntimeError as e:
        ok, det = needle in str(e), str(e)[:110]
    restore(); check(label, ok, det)
def noisy_loader(p, compile=False):
    m = load_fake(p); m.noise = 0.5 if "resnet50v2" in str(p) else 0.0; return m
expect_failure("tamper: a reloaded model predicts differently -> caught", "resnet50v2.keras: predictions differ", lambda: ns["keras"].models.__setattr__("load_model", noisy_loader))
def wrong_shape(p, compile=False):
    m = load_fake(p)
    if "mobilenetv2" in str(p): m.input_shape = (None, 128, 128, 3)
    return m
expect_failure("tamper: wrong input shape -> caught", "mobilenetv2.keras: input shape", lambda: ns["keras"].models.__setattr__("load_model", wrong_shape))
expect_failure("tamper: corrupt model file -> caught", "efficientnetb0.keras: cannot be loaded", lambda: (mdir / "efficientnetb0.keras").write_bytes(b"garbage"))
expect_failure("tamper: best_model.keras deleted -> caught", "missing file: best_model.keras", lambda: (mdir / "best_model.keras").unlink())
expect_failure("tamper: class_names.json order swapped -> caught", "class_names.json order", lambda: (mdir / "class_names.json").write_text(json.dumps(CLASSES[::-1])))
expect_failure("tamper: best_model.keras is a different model than chosen -> caught", "best_model.keras: predictions differ", lambda: shutil.copy(mdir / "custom_cnn.keras", mdir / "best_model.keras"))
expect_failure("tamper: preprocessing_config.json missing -> caught", "missing file: preprocessing_config.json", lambda: (mdir / "preprocessing_config.json").unlink())

# ================================================================= PART 3: dataset without a recognisable 'no tumor' class -> strict JSON (null, not NaN)
CB = ["alpha", "beta", "gamma", "delta"]; data2 = tmp / "ds2"; build_dataset(data2, CB, train_n=60, test_n=30)
out2 = tmp / "out2"; ns2 = fresh_env(data2, out2)
run_cells(ns2, TRAIN, start="# Pure-Python helpers"); run_cells(ns2, EVAL); run_cells(ns2, BUNDLE)
info2 = strict_json(out2 / "models" / "best_model_info.json")
check("no 'no tumor' class: metadata is strict JSON with null for tumor detection recall", ns2["NO_TUMOR"] is None and info2["no_tumor_class"] is None and info2["validation_metrics"]["tumor_detection_recall"] is None and info2["test_metrics"]["tumor_detection_recall"] is None)
check("no 'no tumor' class: bundle still verifies and classes are the new names", json.load(open(out2 / "models" / "class_names.json")) == sorted(CB))

# ================================================================= PART 4: static checks
tc = cell("# Train the models.")
check("checkpoints go to CKPT_DIR, never into models/", "CKPT_DIR" in tc and "os.path.join(MODEL_DIR, \"custom_cnn_best" not in tc and "_head.keras" in tc and "MODEL_DIR, f\"{stem}_head" not in tc)
check("app expects the same file names the notebook writes", all(s in open(ROOT / "app.py").read() + open(ROOT / "app_logic.py").read() for s in ("best_model.keras", "class_names.json", "preprocessing_config.json", "best_model_info.json")))
for t in code_cells(): compile(t, "<cell>", "exec")
check("every code cell compiles", True)

shutil.rmtree(tmp, ignore_errors=True); shutil.rmtree(td, ignore_errors=True)
print(f"\n{sum(R)}/{len(R)} checks passed")