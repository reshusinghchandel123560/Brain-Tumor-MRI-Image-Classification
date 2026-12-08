"""Stage 3 test: preprocessing parity, caching, iterator, class-weight rule and augmentation settings (SYNTHETIC data).

Proves: the notebook, the app and the training arrays use identical preprocessing; the cache and iterator behave; class weights
are only used for imbalanced data. Does NOT prove anything about real MRI images, and the Keras augmentation layers / tf.data
pipeline need TensorFlow, so they are only syntax-checked here (Chart 12 on Colab is the real check).
Run from the project root:   python tests/test_stage3_preprocessing.py
"""
import os, sys, json, ast, shutil, tempfile, types, contextlib, io
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from PIL import Image

os.environ["MPLBACKEND"] = "Agg"
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
NB = json.load(open(ROOT / "notebook" / "Brain_Tumor_MRI_Classification.ipynb"))
import preprocessing as shared

tf = types.ModuleType("tensorflow"); tf.__version__ = "stub"
tf.config = NS(list_physical_devices=lambda kind: []); tf.data = NS(AUTOTUNE=-1); tf.random = NS(set_seed=lambda s: None)
tf.keras = types.ModuleType("tensorflow.keras"); tf.keras.layers = types.ModuleType("tensorflow.keras.layers")
tf.keras.callbacks = types.ModuleType("tensorflow.keras.callbacks")
sys.modules.update({"tensorflow": tf, "tensorflow.keras": tf.keras, "tensorflow.keras.layers": tf.keras.layers, "tensorflow.keras.callbacks": tf.keras.callbacks})
tq = types.ModuleType("tqdm"); tqa = types.ModuleType("tqdm.auto"); tqa.tqdm = lambda x, **k: x
sys.modules["tqdm"], sys.modules["tqdm.auto"] = tq, tqa

def code_cells(): return ["".join(c["source"]) for c in NB["cells"] if c["cell_type"] == "code"]
def cell(prefix):
    h = [t for t in code_cells() if t.lstrip().startswith(prefix)]; assert len(h) == 1, (prefix, len(h)); return h[0]

WANTED = ["# Import Libraries", "# Locate the dataset", "# Dataset Info: one pass", "# Dataset Duplicate Value Count", "# Dataset summary",
          "# Helpers for the EDA charts", "# Make the dataset analysis ready", "# Data quality report",
          "# Preprocessing: ONE function", "# Safety check: after cleaning"]
def run(data, out, over=None, upto=None, ns=None):
    """Run the wanted notebook cells in notebook order; stop BEFORE the cell starting with `upto`."""
    old = dict(os.environ); os.environ.update({"BRAIN_MRI_DATA": str(data), "BRAIN_MRI_OUT": str(out)})
    ns = ns or {"display": print, "__name__": "__main__"}; logs = {}
    try:
        for t in code_cells():
            if upto and t.lstrip().startswith(upto): break
            if not any(t.lstrip().startswith(w) for w in WANTED): continue
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(t, ns)
                if t.lstrip().startswith("# Import Libraries"): ns.update(over or {})
            logs[t.splitlines()[0]] = buf.getvalue()
    finally:
        os.environ.clear(); os.environ.update(old)
    return ns, logs

R = []
def check(name, cond, detail=""):
    R.append(bool(cond)); print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]; _c = [0]
def build(root, counts, sizes=((40, 32), (64, 48), (50, 50))):
    for split, per in counts.items():
        for c, n in per.items():
            for k in range(n):
                _c[0] += 1; p = Path(root) / split / c / f"{c}_{k}.jpg"; p.parent.mkdir(parents=True, exist_ok=True)
                w, h = sizes[k % len(sizes)]
                Image.fromarray(np.random.default_rng(_c[0]).integers(0, 255, (h, w), dtype=np.uint8)).save(p)

tmp = Path(tempfile.mkdtemp(prefix="stage3_"))

# ---------------------------------------------------------------- 1. the preprocessing function itself
f = shared.preprocess_pil
g = Image.fromarray(np.random.default_rng(1).integers(0, 255, (80, 100), dtype=np.uint8))
a = f(g); check("grayscale -> (224,224,3) uint8", a.shape == (224, 224, 3) and a.dtype == np.uint8)
check("grayscale is copied to 3 identical channels", (a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all())
for m in ("RGB", "RGBA", "P", "LA"):
    im = g.convert(m); check(f"mode {m} accepted", f(im).shape == (224, 224, 3))
ramp = np.tile(np.linspace(0, 60000, 300, dtype=np.uint16), (200, 1))
a16 = f(Image.fromarray(ramp)); check("16-bit scan is stretched to 0-255, not clipped", a16.min() == 0 and a16.max() >= 254 and 100 < a16.mean() < 160, f"min {a16.min()} max {a16.max()} mean {a16.mean():.0f}")
white = Image.new("L", (100, 50), 255)
sq, pad = f(white, mode="squash"), f(white, mode="pad")
check("squash: no black padding", sq.min() >= 250)
rows = int((pad.max(axis=(1, 2)) > 200).sum()); check("pad: keeps proportions, black bars top and bottom", abs(rows - 112) <= 1 and pad[0].max() == 0 and pad[-1].max() == 0, f"image rows {rows}")
try: f(g, mode="zoom"); ok = False
except ValueError: ok = True
check("unknown resize mode raises a clear error", ok)

# ---------------------------------------------------------------- 2. notebook uses the SAME code as the shared module
mod_text = open(ROOT / "preprocessing.py").read(); shared_src = mod_text[mod_text.index("_BILINEAR ="):].strip()
cellA = cell("# Preprocessing: ONE function")
check("notebook cell contains the shared function text exactly", shared_src in cellA)

# ---------------------------------------------------------------- 3. full pipeline on synthetic data (imbalanced)
d = tmp / "imb"; build(d / "ds", {"Training": {"glioma": 30, "meningioma": 25, "notumor": 6, "pituitary": 20}, "Testing": {c: 8 for c in CLASSES}})
ns, logs = run(d / "ds", d / "out")
df, X = ns["df"], ns["X_all"]
check("cache array shape/dtype", X.shape == (len(df), 224, 224, 3) and X.dtype == np.uint8, str(X.shape))
good = all(np.array_equal(X[ns["train_df"].idx.iloc[k]], shared.preprocess_pil(Image.open(ns["train_df"].path.iloc[k]))) for k in range(0, len(ns["train_df"]), 7))
check("cached training arrays == shared function applied to the original files", good)
check("notebook function output == shared module output", all(np.array_equal(ns["preprocess_pil"](Image.open(p)), shared.preprocess_pil(Image.open(p))) for p in df.path.iloc[:10]))
check("rows of test_df point at the right image (idx alignment)", all(np.array_equal(X[r.idx], shared.preprocess_pil(Image.open(r.path))) for r in ns["test_df"].head(10).itertuples()))
cfg = json.load(open(d / "out" / "models" / "preprocessing_config.json"))
check("preprocessing_config.json saved with img size, resize mode and per-model scaling", cfg["img_size"] == [224, 224] and cfg["resize_mode"] == "squash" and cfg["scaling_inside_model"]["EfficientNetB0"] is None and cfg["scaling_inside_model"]["MobileNetV2"] == [1 / 127.5, -1.0])

# cache reuse and invalidation
ns2, logs2 = run(d / "ds", d / "out")
check("second run loads the cache instead of rebuilding", "loaded from cache" in next(v for k, v in logs2.items() if k.startswith("# Safety check")))
n_files = len(list((d / "out" / "cache").glob("*.npy")))
ns3, _ = run(d / "ds", d / "out", over={"RESIZE_MODE": "pad"})
check("changing RESIZE_MODE creates a new cache file", len(list((d / "out" / "cache").glob("*.npy"))) == n_files + 1)
check("pad mode arrays differ from squash arrays", not np.array_equal(ns3["X_all"], X))

# iterator
tr = ns["train_df"]; ns["np"].random.seed(0)
it = list(ns["sample_iterator"](tr, False))
check("validation/test iterator keeps order and labels", all(int(y) == int(tr.y.iloc[k]) and np.array_equal(x, X[tr.idx.iloc[k]].astype("float32")) for k, (x, y) in enumerate(it)))
e1 = [int(y) for _, y in ns["sample_iterator"](tr, True)]; e2 = [int(y) for _, y in ns["sample_iterator"](tr, True)]
check("training iterator covers every image once per epoch", sorted(e1) == sorted(tr.y.astype(int).tolist()))
check("training order is reshuffled each epoch", e1 != e2 and e1 != tr.y.astype(int).tolist())
check("yielded images are float32 0-255", it[0][0].dtype == np.float32 and it[0][0].max() <= 255)

# class weights
cnt = tr.label.value_counts(); ratio = cnt.max() / cnt.min()
cw = ns["class_weight"]
check("imbalanced data -> class weights used", ns["USE_CLASS_WEIGHTS"] and isinstance(cw, dict), f"ratio {ratio:.2f}")
names = ns["class_names"]; k = len(names)
check("class weights follow n/(k*count)", all(abs(cw[i] - len(tr) / (k * cnt[names[i]])) < 1e-6 for i in range(k)))
check("smallest class gets the largest weight", max(cw, key=cw.get) == names.index(cnt.idxmin()))
d2 = tmp / "bal"; build(d2 / "ds", {"Training": {c: 15 for c in CLASSES}, "Testing": {c: 8 for c in CLASSES}})
nsb, _ = run(d2 / "ds", d2 / "out")
check("balanced data -> class weights NOT used (None)", nsb["class_weight"] is None and not nsb["USE_CLASS_WEIGHTS"])

# guards
nsg, _ = run(d2 / "ds", d2 / "out", upto="# Safety check: after cleaning")
nsg["val_df"] = nsg["val_df"][nsg["val_df"].label != "notumor"].copy()
try: exec(cell("# Safety check: after cleaning"), nsg); ok = False
except ValueError as e: ok = "val split has no images" in str(e)
check("a class missing from a split stops the run with a clear message", ok)
nsm, _ = run(d2 / "ds", d2 / "out", upto="# Safety check: after cleaning")
nsm["MAX_CACHE_GB"] = 1e-9
try: exec(cell("# Safety check: after cleaning"), nsm); ok = False
except MemoryError: ok = True
check("memory guard stops oversized caches", ok)

# ---------------------------------------------------------------- 4. TRAIN / INFERENCE PARITY: app vs notebook helper vs training array
class FakeModel:
    def predict(self, arr, verbose=0): self.seen = arr; return np.array([[0.1, 0.2, 0.3, 0.4]])
def extract(src, name):
    tree = ast.parse(src)
    return next(ast.get_source_segment(src, n) for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
import app_logic
app_src = open(ROOT / "app.py").read() + open(ROOT / "app_logic.py").read()
nb_pred_src = extract(cell("def predict_image"), "predict_image")
nb_ns = {"np": np, "Image": Image, "preprocess_pil": ns["preprocess_pil"], "IMG_SIZE": ns["IMG_SIZE"], "RESIZE_MODE": ns["RESIZE_MODE"],
         "best_model": FakeModel(), "class_names": names}; exec(nb_pred_src, nb_ns)
same_all = True
for r in ns["test_df"].head(8).itertuples():
    m_app, m_nb = FakeModel(), FakeModel()
    app_logic.predict_image(m_app, Image.open(r.path), names, (224, 224), "squash")
    nb_ns["predict_image"](r.path, m_nb)
    train_arr = X[r.idx].astype("float32")[None]
    same_all &= np.array_equal(m_app.seen, train_arr) and np.array_equal(m_nb.seen, train_arr) and m_app.seen.dtype == np.float32
check("model input is IDENTICAL in training array, notebook helper and app predict()", same_all)
check("app code imports the shared function and no longer resizes by itself", "from preprocessing import preprocess_pil" in app_src and ".resize(" not in app_src)

# ---------------------------------------------------------------- 5. static checks of the TensorFlow-dependent cells
aug = cell("AUG = {"); models_src = cell("def build_custom_cnn") + cell("BACKBONES = {")
check("augmentation: horizontal flip only, black fill, small ranges", '"flip": "horizontal"' in aug and "vertical" not in aug and aug.count('fill_mode="constant"') == 3 and '"rotation": 0.03' in aug and '"zoom": 0.10' in aug)
check("models take their scaling from MODEL_SCALING (no duplicated numbers)", "MODEL_SCALING" in models_src and "127.5" not in models_src and "1.0 / 255" not in models_src)
for t in (aug, cell("# tf.data pipelines built on the cached")): compile(t, "<cell>", "exec")
check("augmentation and tf.data cells compile", True)

shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{sum(R)}/{len(R)} checks passed")