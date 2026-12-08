"""Shared test helpers: fake TensorFlow/Keras, notebook cell runner, synthetic dataset builder, fake models with planted errors.
Used by tests/test_stage5_bundle.py. Nothing here touches real TensorFlow or real MRI data."""
import os, sys, json, types, contextlib, io
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
from PIL import Image

os.environ["MPLBACKEND"] = "Agg"
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
NB = json.load(open(ROOT / "notebook" / "Brain_Tumor_MRI_Classification.ipynb"))

tf = types.ModuleType("tensorflow"); tf.__version__ = "stub-2.99"
tf.config = NS(list_physical_devices=lambda kind: []); tf.data = NS(AUTOTUNE=-1); tf.random = NS(set_seed=lambda s: None)
tf.keras = types.ModuleType("tensorflow.keras"); tf.keras.layers = types.ModuleType("tensorflow.keras.layers")
tf.keras.callbacks = types.ModuleType("tensorflow.keras.callbacks")
sys.modules.update({"tensorflow": tf, "tensorflow.keras": tf.keras, "tensorflow.keras.layers": tf.keras.layers, "tensorflow.keras.callbacks": tf.keras.callbacks})
_tq = types.ModuleType("tqdm"); _tqa = types.ModuleType("tqdm.auto"); _tqa.tqdm = lambda x, **k: x
sys.modules["tqdm"], sys.modules["tqdm.auto"] = _tq, _tqa

def code_cells(): return ["".join(c["source"]) for c in NB["cells"] if c["cell_type"] == "code"]
def cell(prefix):
    h = [t for t in code_cells() if t.lstrip().startswith(prefix)]; assert len(h) == 1, (prefix, len(h)); return h[0]

BASE = ["# Import Libraries", "# Locate the dataset", "# Dataset Info: one pass", "# Dataset Duplicate Value Count", "# Dataset summary",
        "# Helpers for the EDA charts", "# Make the dataset analysis ready", "# Data quality report", "# Preprocessing: ONE function", "# Safety check: after cleaning"]
TRAIN = ["# Pure-Python helpers", "# Keras helpers", "# Train the models."]
EVAL = ["# Score every trained model", "# Choose the deployment model", "def predict_image"] + [f"# Chart - {n} visualization code" for n in range(13, 20)] + [f"# Facts for Chart {n} (" for n in range(13, 20)]
BUNDLE = ["# Bundle helpers (pure Python", "# Reload every saved model file", "# Manifest (checksums"]

def run_cells(ns, prefixes, start=None, stop=None, over=None):
    started, logs = start is None, {}
    for t in code_cells():
        s = t.lstrip()
        if stop and s.startswith(stop): break
        if not started:
            started = s.startswith(start)
            if not started: continue
        if not any(s.startswith(p) for p in prefixes): continue
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(t, ns)
            if s.startswith("# Import Libraries"): ns.update(over or {})
        logs[t.splitlines()[0]] = buf.getvalue()
    return logs

_c = [0]
def build_dataset(root, classes, train_n=100, test_n=50):
    for split, n in (("Training", train_n), ("Testing", test_n)):
        for c in classes:
            for k in range(n):
                _c[0] += 1; p = Path(root) / split / c / f"{c}_{k}.jpg"; p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.random.default_rng(_c[0]).integers(0, 255, (32, 40), dtype=np.uint8)).save(p)

PLAN = {"Custom CNN": (0.30, 0.30), "MobileNetV2": (0.20, 0.03), "ResNet50V2": (0.02, 0.25), "EfficientNetB0": (0.15, 0.15)}   # (val error, test error)
class FakeOOM(Exception): pass

class FakeDS:
    def __init__(self, d, batch):
        self.y = d["y"].values; self.split = d["split"].iloc[0]; self.batch = batch
    def take(self, k): return FakeDS(pd.DataFrame({"y": self.y[:self.batch], "split": [self.split] * min(self.batch, len(self.y))}), self.batch)

class FakeModel:
    """Predicts with a planted, exactly known error pattern. predict(ndarray) is deterministic per (model name, input)."""
    input_shape, output_shape = (None, 224, 224, 3), (None, 4)
    def __init__(self, name, noise=0.0, nclasses=4): self.name, self.calls, self.noise = name, 0, noise; self.output_shape = (None, nclasses); self.nclasses = nclasses
    def fit(self, ds, validation_data=None, epochs=1, **kw):
        self.calls += 1; n = min(epochs, 3); vl = [0.5, 0.4, 0.3] if self.calls == 2 else [1.0, 0.8, 0.6]
        return NS(history={"loss": [1.0] * n, "accuracy": [0.6] * n, "val_loss": vl[:n], "val_accuracy": [0.55] * n})
    def get_weights(self): return ["w"]
    def set_weights(self, w): pass
    def count_params(self): return 1234567
    def save(self, path): Path(path).write_text(json.dumps({"name": self.name, "k": self.nclasses}) + "\n" + "x" * 3000)
    def predict(self, ds, verbose=0):
        k = self.nclasses
        if isinstance(ds, np.ndarray):
            m = ds.mean(axis=(1, 2, 3)); seed = sum(map(ord, self.name))
            z = np.stack([np.sin(m * (j + 1) + seed + self.noise * 7) for j in range(k)], axis=1); e = np.exp(z); return e / e.sum(1, keepdims=True)
        err = PLAN[self.name][0 if ds.split == "val" else 1]; period = max(2, round(1 / err)); pred = ds.y.copy()
        for i in range(0, len(pred), period): pred[i] = (pred[i] + 1) % k
        pr = np.full((len(pred), k), 0.02); pr[np.arange(len(pred)), pred] = 0.94; return pr

def load_fake(path):
    head = Path(path).read_text().splitlines()[0]; meta = json.loads(head)     # raises ValueError on a corrupt file, like a real loader
    return FakeModel(meta["name"], nclasses=meta["k"])

def fresh_env(data, out, nclasses=4):
    os.environ.update({"BRAIN_MRI_DATA": str(data), "BRAIN_MRI_OUT": str(out)})
    ns = {"display": print, "__name__": "__main__"}
    run_cells(ns, BASE, stop="# Pure-Python helpers")
    ns["tf"].errors = NS(ResourceExhaustedError=FakeOOM)
    ns["keras"] = NS(utils=NS(set_random_seed=lambda s: None), backend=NS(clear_session=lambda: None), models=NS(load_model=lambda p, compile=False: load_fake(p)), __version__="fake-3.99")
    ns["callbacks"] = NS(EarlyStopping=lambda **k: k, ModelCheckpoint=lambda *a, **k: k, ReduceLROnPlateau=lambda **k: k)
    ns["build_custom_cnn"] = lambda n, **k: FakeModel("Custom CNN", nclasses=nclasses)
    ns["build_transfer"] = lambda name, n: (FakeModel(name, nclasses=nclasses), None)
    ns["unfreeze_top"] = lambda model, base: None
    ns["make_ds"] = lambda d, training=False: FakeDS(d, ns["BATCH"])
    ns["BEST_HP"] = {"lr": 1e-3, "dropout": 0.4}
    ns["AUG"] = {"flip": "horizontal", "rotation": 0.03, "zoom": 0.10, "shift": 0.05, "brightness": 0.15}
    ns["BATCH"] = 32; ns["EPOCHS_CNN"] = ns["EPOCHS_HEAD"] = ns["EPOCHS_FT"] = 3
    ns["train_ds"], ns["val_ds"], ns["test_ds"] = (FakeDS(ns[k], 32) for k in ("train_df", "val_df", "test_df"))
    return ns
