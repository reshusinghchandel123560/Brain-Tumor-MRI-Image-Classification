"""Stage 4 test: training orchestration, evaluation and model selection, using FAKE models on SYNTHETIC data.

The real Keras models and the real dataset are NOT used (no TensorFlow here). Fake models make predictions with a known, planted
error pattern, so every number the notebook reports can be checked against ground truth. What this proves: the notebook's own
training loop, resume logic, out-of-memory fallback, failure isolation, metrics, selection rule, file outputs and charts are wired
correctly. What it does NOT prove: that real networks train well, that Keras 3 saves/loads them, or any real accuracy.
Run from the project root:   python tests/test_stage4_training_eval.py
"""
import os, sys, json, shutil, tempfile, types, contextlib, io, time
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

os.environ["MPLBACKEND"] = "Agg"
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
NB = json.load(open(ROOT / "notebook" / "Brain_Tumor_MRI_Classification.ipynb"))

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

R = []
def check(name, cond, detail=""):
    R.append(bool(cond)); print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))

BASE = ["# Import Libraries", "# Locate the dataset", "# Dataset Info: one pass", "# Dataset Duplicate Value Count", "# Dataset summary",
        "# Helpers for the EDA charts", "# Make the dataset analysis ready", "# Data quality report", "# Preprocessing: ONE function", "# Safety check: after cleaning"]
def run_cells(ns, prefixes, start=None, stop=None, over=None):
    """Execute matching notebook cells in notebook order. Returns {first line: printed text}."""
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

# ================================================================= PART 1: pure helpers
ns = {"display": print, "__name__": "__main__"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(cell("# Import Libraries"), ns); exec(cell("# Pure-Python helpers"), ns)
F = ns
names = ["glioma", "meningioma", "notumor", "pituitary"]
check("detect_no_tumor_class: 'notumor'", F["detect_no_tumor_class"](names) == "notumor")
check("detect_no_tumor_class: 'No Tumor' / 'Normal' variants", F["detect_no_tumor_class"](["Glioma", "No Tumor", "Pituitary"]) == "No Tumor" and F["detect_no_tumor_class"](["a", "Normal"]) == "Normal")
check("detect_no_tumor_class: unknown or ambiguous -> None", F["detect_no_tumor_class"](["a", "b"]) is None and F["detect_no_tumor_class"](["normal", "healthy", "x"]) is None)
check("detect_no_tumor_class: override honoured, bad override raises", F["detect_no_tumor_class"](["a", "b"], "b") == "b")
try: F["detect_no_tumor_class"](["a", "b"], "zzz"); ok = False
except ValueError: ok = True
check("detect_no_tumor_class: unknown override raises", ok)

# planted confusion: 12 glioma (2 missed as notumor, 1 as pituitary), 5 meningioma (all right), 10 notumor (3 flagged as tumor), 8 pituitary (all right)
y_true = np.array([0] * 12 + [1] * 5 + [2] * 10 + [3] * 8)
y_pred = np.array([0] * 9 + [2] * 2 + [3] * 1 + [1] * 5 + [2] * 7 + [0] * 2 + [3] * 1 + [3] * 8)
probs = np.full((35, 4), 0.02); probs[np.arange(35), y_pred] = 0.94
m = F["compute_metrics"](y_true, probs, names, "notumor")
p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=range(4), average="macro", zero_division=0)
check("compute_metrics: accuracy / macro P, R, F1 equal scikit-learn", abs(m["accuracy"] - accuracy_score(y_true, y_pred)) < 1e-12 and abs(m["precision_macro"] - p) < 1e-12 and abs(m["recall_macro"] - r) < 1e-12 and abs(m["f1_macro"] - f1) < 1e-12)
check("compute_metrics: tumor detection recall = 23/25 tumors not missed as 'no tumor'", abs(m["tumor_detection_recall"] - 23 / 25) < 1e-12, str(m["tumor_detection_recall"]))
check("compute_metrics: false alarm rate = 3/10 healthy flagged as tumor", abs(m["false_alarm_rate"] - 0.3) < 1e-12)
check("compute_metrics: min tumor-class recall = glioma 9/12", abs(m["min_tumor_class_recall"] - 0.75) < 1e-12)
check("compute_metrics: per-class table and confusion matrix shapes", m["per_class"].shape == (4, 4) and m["confusion"].shape == (4, 4) and m["confusion"][0, 2] == 2)
m2 = F["compute_metrics"](y_true, probs, names, None)
check("compute_metrics without a no-tumor class: NaN detection recall, min over all classes", np.isnan(m2["tumor_detection_recall"]) and abs(m2["min_tumor_class_recall"] - m["per_class"]["recall"].min()) < 1e-12)

lo_a, hi_a, lo_f, hi_f = F["bootstrap_ci"](y_true, y_pred, 4, n=300)
check("bootstrap CI contains the point estimate", lo_a <= m["accuracy"] <= hi_a and lo_f <= m["f1_macro"] <= hi_f, f"{lo_a:.2f}-{hi_a:.2f}")
big_true = np.tile(y_true, 10); big_pred = np.tile(y_pred, 10); bl, bh, _, _ = F["bootstrap_ci"](big_true, big_pred, 4, n=300)
check("bootstrap CI narrows with more data", (bh - bl) < (hi_a - lo_a))
check("bootstrap CI is reproducible for the same seed", F["bootstrap_ci"](y_true, y_pred, 4, n=100) == F["bootstrap_ci"](y_true, y_pred, 4, n=100))
perfect = F["bootstrap_ci"](y_true, y_true, 4, n=50); check("perfect predictions give CI (1, 1)", perfect == (1.0, 1.0, 1.0, 1.0))

g, tr_ = F["macro_roc"](y_true, np.eye(4)[y_true] * 0.9 + 0.025, 4)
check("macro ROC of perfect probabilities reaches the top-left corner", tr_[0] >= 0.999 and np.trapezoid(tr_, g) > 0.999)
rng = np.random.default_rng(0); rp = rng.random((4000, 4)); ry = rng.integers(0, 4, 4000)
g, tr_ = F["macro_roc"](ry, rp, 4); check("macro ROC of random scores stays near the diagonal", np.abs(tr_ - g).max() < 0.12, f"{np.abs(tr_ - g).max():.3f}")

def tab(rows): return pd.DataFrame(rows, columns=["F1 (macro)", "Tumor detection recall", "Min tumor-class recall", "ms / image"], index=[f"m{i}" for i in range(len(rows))])
w, why, close = F["choose_best"](tab([[0.90, 0.99, 0.9, 5], [0.95, 0.90, 0.8, 9], [0.80, 1.0, 1.0, 1]]), 0.01)
check("choose_best: clear F1 winner", w == "m1" and close == ["m1"], why)
w, _, close = F["choose_best"](tab([[0.950, 0.90, 0.8, 9], [0.945, 0.99, 0.9, 20], [0.80, 1.0, 1.0, 1]]), 0.01)
check("choose_best: within tolerance -> higher tumor detection recall wins", w == "m1" and close == ["m0", "m1"])
w, _, _ = F["choose_best"](tab([[0.950, 0.99, 0.9, 20], [0.949, 0.99, 0.9, 5]]), 0.01)
check("choose_best: full tie -> faster model wins", w == "m1")
w, _, _ = F["choose_best"](tab([[0.95, np.nan, 0.7, 9], [0.95, np.nan, 0.9, 20]]), 0.01)
check("choose_best: no 'no tumor' class -> falls back to min tumor-class recall", w == "m1")
w, _, _ = F["choose_best"](tab([[0.95, 0.9, 0.9, 9], [0.93, 1.0, 1.0, 1]]), 0.01)
check("choose_best: just outside tolerance is excluded", w == "m0")

fp1 = F["training_fingerprint"](a=1, aug={"zoom": 0.1}); fp2 = F["training_fingerprint"](aug={"zoom": 0.1}, a=1); fp3 = F["training_fingerprint"](a=1, aug={"zoom": 0.2})
check("fingerprint: stable for same settings, different when settings change", fp1 == fp2 != fp3)
td = Path(tempfile.mkdtemp(prefix="s4pure_")); F["save_run"](td / "r.json", {"fingerprint": fp1, "x": 1})
check("load_run: same fingerprint returns record; different or missing returns None", F["load_run"](td / "r.json", fp1)["x"] == 1 and F["load_run"](td / "r.json", fp3) is None and F["load_run"](td / "none.json", fp1) is None)

class FakeOOM(Exception): pass
calls = []
def train_fn(b):
    calls.append(b)
    if b > 8: raise FakeOOM()
    return "ok"
res, used = F["run_with_batch_fallback"](train_fn, (FakeOOM,), 32, 4)
check("batch fallback: 32 -> 16 -> 8 then succeeds", res == "ok" and used == 8 and calls == [32, 16, 8], str(calls))
try: F["run_with_batch_fallback"](lambda b: (_ for _ in ()).throw(FakeOOM()), (FakeOOM,), 8, 8); ok = False
except RuntimeError as e: ok = "Out of memory" in str(e)
check("batch fallback: gives up with a clear message at the minimum batch", ok)
try: F["run_with_batch_fallback"](lambda b: (_ for _ in ()).throw(KeyError("x")), (FakeOOM,), 32, 4); ok = False
except KeyError: ok = True
check("batch fallback: other errors are not swallowed", ok)

# ================================================================= PART 2: training + evaluation with fake models
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]; _c = [0]
def build(root, counts):
    for split, per in counts.items():
        for c, n in per.items():
            for k in range(n):
                _c[0] += 1; p = Path(root) / split / c / f"{c}_{k}.jpg"; p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.random.default_rng(_c[0]).integers(0, 255, (32, 40), dtype=np.uint8)).save(p)

tmp = Path(tempfile.mkdtemp(prefix="stage4_")); data = tmp / "ds"
build(data, {"Training": {c: 100 for c in CLASSES}, "Testing": {c: 50 for c in CLASSES}})

# planted behaviour: (validation error rate, test error rate). Errors happen at every `period`-th image, so accuracy is known exactly.
PLAN = {"Custom CNN": (0.30, 0.30), "MobileNetV2": (0.20, 0.03), "ResNet50V2": (0.02, 0.25), "EfficientNetB0": (0.15, 0.15)}
state = {"fits": 0, "fail": set(), "ns": None}
class FakeOOM2(Exception): pass

class FakeDS:
    def __init__(self, d, batch, n=None):
        self.y = d["y"].values[:n] if n else d["y"].values; self.split = d["split"].iloc[0]; self.batch = batch
    def take(self, k): return FakeDS(pd.DataFrame({"y": self.y[:self.batch], "split": [self.split] * min(self.batch, len(self.y))}), self.batch)

class FakeModel:
    def __init__(self, name): self.name, self.calls = name, 0
    def fit(self, ds, validation_data=None, epochs=1, **kw):
        if self.name in state["fail"]: raise ValueError("planted failure")
        if self.name == "EfficientNetB0" and ds.batch > 16: raise FakeOOM2("planted out of memory")
        state["fits"] += 1; self.calls += 1; n = min(epochs, 3)
        ft = self.calls == 2
        vl = ([0.9, 0.7, 0.62] if self.name == "ResNet50V2" else [0.5, 0.4, 0.3]) if ft else [1.0, 0.8, 0.6]
        return NS(history={"loss": [1.0] * n, "accuracy": [0.6] * n, "val_loss": vl[:n], "val_accuracy": [0.55] * n})
    def get_weights(self): return ["w"]
    def set_weights(self, w): state["kept_head"] = self.name
    def count_params(self): return 1234567
    def save(self, path): Path(path).write_text(json.dumps({"name": self.name}) + "x" * 2000)
    def predict(self, ds, verbose=0):
        if isinstance(ds, np.ndarray): return np.array([[0.1, 0.2, 0.3, 0.4]])
        err = PLAN[self.name][0 if ds.split == "val" else 1]; period = max(2, round(1 / err))
        pred = ds.y.copy()
        for i in range(0, len(pred), period): pred[i] = (pred[i] + 1) % 4
        pr = np.full((len(pred), 4), 0.02); pr[np.arange(len(pred)), pred] = 0.94
        return pr

def load_fake(path): return FakeModel(json.loads(Path(path).read_text()[:Path(path).read_text().index("}") + 1])["name"])
def expected_acc(name, split, n): err = PLAN[name][0 if split == "val" else 1]; period = max(2, round(1 / err)); return 1 - len(range(0, n, period)) / n

def fresh_env(out):
    os.environ.update({"BRAIN_MRI_DATA": str(data), "BRAIN_MRI_OUT": str(out)})
    ns = {"display": print, "__name__": "__main__"}
    run_cells(ns, BASE, stop="# Pure-Python helpers")
    ns["tf"].errors = NS(ResourceExhaustedError=FakeOOM2)
    ns["keras"] = NS(utils=NS(set_random_seed=lambda s: None), backend=NS(clear_session=lambda: None), models=NS(load_model=load_fake), __version__="fake")
    ns["callbacks"] = NS(EarlyStopping=lambda **k: k, ModelCheckpoint=lambda *a, **k: k, ReduceLROnPlateau=lambda **k: k)
    ns["build_custom_cnn"] = lambda n, **k: FakeModel("Custom CNN")
    ns["build_transfer"] = lambda name, n: (FakeModel(name), None)
    ns["unfreeze_top"] = lambda model, base: None
    ns["make_ds"] = lambda d, training=False: FakeDS(d, ns["BATCH"])
    ns["BEST_HP"] = {"lr": 1e-3, "dropout": 0.4}
    ns["AUG"] = {"flip": "horizontal", "rotation": 0.03, "zoom": 0.10, "shift": 0.05, "brightness": 0.15}
    ns["BATCH"] = 32; ns["EPOCHS_CNN"] = ns["EPOCHS_HEAD"] = ns["EPOCHS_FT"] = 3
    ns["train_ds"], ns["val_ds"], ns["test_ds"] = (FakeDS(ns[k], 32) for k in ("train_df", "val_df", "test_df"))   # built in section 5 of the real notebook
    return ns
TRAIN = ["# Pure-Python helpers", "# Keras helpers", "# Train the models."]
EVAL = ["# Score every trained model", "# Choose the deployment model", "def predict_image"] + [f"# Chart - {n} visualization code" for n in range(13, 20)] + [f"# Facts for Chart {n} (" for n in range(13, 20)]

out = tmp / "out"; ns = fresh_env(out)
logs = run_cells(ns, TRAIN, start="# Pure-Python helpers")
tlog = logs[[k for k in logs if k.startswith("# Train the models")][0]]
check("all four .keras files saved", all((out / "models" / f"{n}.keras").exists() for n in ("custom_cnn", "mobilenetv2", "resnet50v2", "efficientnetb0")))
check("a training record (history, time, batch size) saved per model", all((out / "histories" / f"{n}_run.json").exists() for n in ("custom_cnn", "mobilenetv2", "resnet50v2", "efficientnetb0")))
summ = pd.read_csv(out / "training_summary.csv", index_col=0)
check("training_summary.csv lists 4 models with train time and best epoch", len(summ) == 4 and {"Train time (min)", "Best epoch", "Epochs run", "Batch size"} <= set(summ.columns))
check("out-of-memory: EfficientNetB0 restarted at batch 16, the others kept 32", summ.loc["EfficientNetB0", "Batch size"] == 16 and summ.loc[["Custom CNN", "MobileNetV2", "ResNet50V2"], "Batch size"].eq(32).all(), str(summ["Batch size"].to_dict()))
check("fine-tuning that does not help -> head-trained weights kept (ResNet50V2 only)", "ResNet50V2: fine-tuning did not improve" in tlog and "MobileNetV2: fine-tuning did not improve" not in tlog and state.get("kept_head") == "ResNet50V2")
check("fit counts: 1 (CNN) + 2 per pretrained model", state["fits"] == 7, str(state["fits"]))
check("boundaries recorded for fine-tuning plots", ns["boundaries"]["MobileNetV2"] == 3 and ns["boundaries"]["Custom CNN"] is None)
check("train-curve figures saved for each model", all((out / "figures" / f"train_curves_{n}.png").exists() for n in ("custom_cnn", "mobilenetv2", "resnet50v2", "efficientnetb0")))

# resume / reuse
before = state["fits"]; run_cells(ns, ["# Keras helpers"], start="# Keras helpers")      # like re-running the notebook after a disconnect
buf = io.StringIO()
with contextlib.redirect_stdout(buf): exec(cell("# Train the models."), ns)
check("second run reuses all four models (no new fits)", state["fits"] == before and buf.getvalue().count("Reused the saved model") == 4 and all(r["reused"] for r in ns["run_records"].values()))
ns["AUG"] = {**ns["AUG"], "zoom": 0.25}
with contextlib.redirect_stdout(io.StringIO()): exec(cell("# Train the models."), ns)
check("changed settings (augmentation) -> models are retrained, not reused", state["fits"] == before + 7, str(state["fits"] - before))
ns["RETRAIN_EXISTING"] = True; b2 = state["fits"]
with contextlib.redirect_stdout(io.StringIO()): exec(cell("# Train the models."), ns)
check("RETRAIN_EXISTING = True forces retraining", state["fits"] == b2 + 7)

# failure isolation
out2 = tmp / "out2"; ns2 = fresh_env(out2); state["fail"] = {"MobileNetV2"}
flogs = run_cells(ns2, TRAIN, start="# Pure-Python helpers")
check("a failing model is recorded and the others still train", "MobileNetV2" in ns2["failed"] and set(ns2["models"]) == {"Custom CNN", "ResNet50V2", "EfficientNetB0"} and "MobileNetV2 FAILED" in "".join(flogs.values()))
state["fail"] = set(ns2["MODELS_TO_TRAIN"]); out3 = tmp / "out3"; ns3 = fresh_env(out3)
try: run_cells(ns3, TRAIN, start="# Pure-Python helpers"); ok = False
except RuntimeError as e: ok = "No model was trained" in str(e)
check("if every model fails the run stops with a clear error", ok)
state["fail"] = set()

# evaluation (use the first, fully trained environment)
ns = fresh_env(tmp / "out4"); run_cells(ns, TRAIN, start="# Pure-Python helpers")
elog = run_cells(ns, EVAL)
sel_log = elog[[k for k in elog if k.startswith("# Choose the deployment model")][0]]
rdf, o4 = ns["results_df"], tmp / "out4"
n_val, n_test = len(ns["val_df"]), len(ns["test_df"])
check("results_df has all required metric columns", {"Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)", "ROC-AUC (ovr)", "Tumor detection recall", "Min tumor-class recall", "Params (M)", "Size (MB)", "ms / image", "Train time (min)", "Accuracy 95% CI", "F1 95% CI"} <= set(rdf.columns))
check("test accuracy of each fake model equals the planted ground truth", all(abs(rdf.loc[n, "Accuracy"] - expected_acc(n, "test", n_test)) < 1e-9 for n in PLAN), str(rdf["Accuracy"].round(3).to_dict()))
check("'no tumor' class auto-detected", ns["NO_TUMOR"] == "notumor")
check("deployment model is chosen on VALIDATION (ResNet50V2), not on test", ns["best_name"] == "ResNet50V2", ns["best_name"])
check("notebook reports that the test ranking disagrees (MobileNetV2) but keeps the choice", "NOTE: the best test macro F1 belongs to MobileNetV2" in sel_log and "choice is kept (ResNet50V2)" in sel_log)
info = json.load(open(o4 / "models" / "best_model_info.json"))
check("best_model.keras and best_model_info.json saved with reason, classes and preprocessing", (o4 / "models" / "best_model.keras").exists() and info["best_model"] == "ResNet50V2" and info["classes"] == CLASSES and info["preprocessing"]["resize_mode"] == "squash" and "selection_reason" in info)
check("comparison, per-class and selection CSV files saved", all((o4 / f).exists() for f in ("model_comparison.csv", "per_class_metrics_test.csv", "selection_table_validation.csv")))
check("validation selection table not influenced by test (uses val metrics)", abs(ns["sel_table"].loc["ResNet50V2", "F1 (macro)"] - ns["eval_rows"]["ResNet50V2"]["val"]["f1_macro"]) < 1e-12 and abs(ns["sel_table"].loc["ResNet50V2", "F1 (macro)"] - rdf.loc["ResNet50V2", "F1 (macro)"]) > 0.05)
check("figures for charts 13-19 saved", all(list((o4 / "figures").glob(f"eval_{n}_*.png")) for n in range(13, 20)))
if os.environ.get("STAGE4_KEEP"): shutil.copytree(o4 / "figures", os.environ["STAGE4_KEEP"], dirs_exist_ok=True)   # optional: keep fake-data figures to eyeball the layout
check("section-8 inference helper works on the chosen and the reloaded model", "Reloaded model prediction" in elog[[k for k in elog if k.startswith("def predict_image")][0]])

# ================================================================= PART 3: static checks
allcode = "\n".join(code_cells())
check("no '.h5' left in any code cell", ".h5" not in allcode)
check("RUN_TUNING and RUN_CV default to False", "RUN_TUNING = False" in allcode and "RUN_CV     = False" in allcode)
check("callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau all used", all(s in cell("# Keras helpers") for s in ("EarlyStopping", "ModelCheckpoint", "ReduceLROnPlateau")))
check("model files use the required names", F["MODEL_FILES"] == {"Custom CNN": "custom_cnn", "MobileNetV2": "mobilenetv2", "ResNet50V2": "resnet50v2", "EfficientNetB0": "efficientnetb0"})
check("selection table is built from validation metrics only", '["val"]' in cell("# Choose the deployment model") and '["test"]' not in cell("# Choose the deployment model").split("sel_table = ")[1].split("best_name,")[0])
for t in code_cells(): compile(t, "<cell>", "exec")
check("every code cell compiles", True)

shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{sum(R)}/{len(R)} checks passed")