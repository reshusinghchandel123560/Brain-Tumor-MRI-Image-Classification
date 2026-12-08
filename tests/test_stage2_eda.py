"""Stage 2 test: runs the notebook's own cleaning + EDA cells (charts 1-11) against SYNTHETIC datasets.

Proves: the cells run without errors on awkward data (constant image size, tiny classes, corrupt/duplicate/leaked files),
the numbers printed match the planted ground truth, and figures + the quality report are saved.
Does NOT prove anything about the real MRI dataset. Chart 12 (augmentation preview) needs TensorFlow and is not run here.
Run from the project root:   python tests/test_stage2_eda.py
"""
import os, sys, json, shutil, tempfile, types, contextlib, io, re
from pathlib import Path
from unittest.mock import MagicMock
import numpy as np
from PIL import Image

os.environ["MPLBACKEND"] = "Agg"
ROOT = Path(__file__).resolve().parents[1]
NB = json.load(open(ROOT / "notebook" / "Brain_Tumor_MRI_Classification.ipynb"))

# Minimal fake TensorFlow: a plain module (a MagicMock confuses matplotlib, which inspects sys.modules["tensorflow"])
from types import SimpleNamespace as NS
tf = types.ModuleType("tensorflow"); tf.__version__ = "stub"
tf.config = NS(list_physical_devices=lambda kind: []); tf.data = NS(AUTOTUNE=-1); tf.random = NS(set_seed=lambda s: None)
tf.keras = types.ModuleType("tensorflow.keras"); tf.keras.layers = types.ModuleType("tensorflow.keras.layers")
tf.keras.callbacks = types.ModuleType("tensorflow.keras.callbacks")
sys.modules.update({"tensorflow": tf, "tensorflow.keras": tf.keras, "tensorflow.keras.layers": tf.keras.layers,
                    "tensorflow.keras.callbacks": tf.keras.callbacks})
tq = types.ModuleType("tqdm"); tqa = types.ModuleType("tqdm.auto"); tqa.tqdm = lambda x, **k: x
sys.modules["tqdm"], sys.modules["tqdm.auto"] = tq, tqa

def cell(prefix):
    hits = [c for c in NB["cells"] if c["cell_type"] == "code" and "".join(c["source"]).lstrip().startswith(prefix)]
    assert len(hits) == 1, (prefix, len(hits)); return "".join(hits[0]["source"])
CONFIG, LOADER = cell("# Import Libraries"), cell("# Locate the dataset")
PIPE = [cell("# Dataset Info: one pass"), cell("# Dataset Duplicate Value Count"), cell("# Make the dataset analysis ready"),
        cell("# Helpers for the EDA charts"), cell("# Dataset summary"), cell("# Data quality report")]
CH = [(n, cell(f"# Chart - {n} visualization code")) for n in range(1, 12)]
FACTS = {n: cell(f"# Facts for Chart {n} (") for n in (1, 3, 4, 5, 6, 7, 8, 10)}

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
_c = [0]
def write_img(path, size=(40, 32)):
    _c[0] += 1; Path(path).parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(_c[0]); Image.fromarray(rng.integers(0, 255, (size[1], size[0]), dtype=np.uint8)).save(path)

def build(root, counts, vary_size=False):
    for split, per_class in counts.items():
        for c, n in per_class.items():
            for k in range(n):
                sz = (40 + 8 * (k % 4), 32 + 8 * (k % 3)) if vary_size else (40, 32)
                write_img(Path(root) / split / c / f"{c}_{k}.jpg", sz)

WANTED = ["# Import Libraries", "# Locate the dataset", "# Dataset Info: one pass", "# Dataset Duplicate Value Count",
          "# Dataset summary", "# Helpers for the EDA charts", "# Make the dataset analysis ready", "# Data quality report"]
WANTED += [f"# Facts for Chart {n} (" for n in (1, 3, 4, 5, 6, 7, 8, 10)] + [f"# Chart - {n} visualization code" for n in range(1, 12)]

def run(data, out, vary=False):
    """Execute the wanted notebook cells in the NOTEBOOK'S OWN ORDER (so a cell that uses something defined later fails here too)."""
    old = dict(os.environ); os.environ.update({"BRAIN_MRI_DATA": str(data), "BRAIN_MRI_OUT": str(out)})
    ns = {"display": print, "__name__": "__main__"}; logs = {}
    try:
        for c in NB["cells"]:
            if c["cell_type"] != "code": continue
            t = "".join(c["source"])
            if not any(t.lstrip().startswith(w) for w in WANTED): continue
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf): exec(t, ns)
            logs[t.splitlines()[0]] = buf.getvalue()
    finally:
        os.environ.clear(); os.environ.update(old)
    return ns, logs

R = []
def check(name, cond, detail=""):
    R.append(bool(cond)); print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))

tmp = Path(tempfile.mkdtemp(prefix="stage2_"))
base_counts = {"Training": {"glioma": 30, "meningioma": 25, "notumor": 3, "pituitary": 20}, "Testing": {c: 8 for c in CLASSES}}

for label, vary in (("A: every image the same size", False), ("B: images of different sizes", True)):
    d = tmp / ("a" if not vary else "b"); build(d / "ds", base_counts, vary)
    try:
        ns, logs = run(d / "ds", d / "out", vary); ok = True; err = ""
    except Exception as e:
        ok, err = False, f"{type(e).__name__}: {e}"
    check(f"{label}: cleaning + summary + quality + charts 1-11 run without errors", ok, err)
    if not ok: continue
    figs = sorted(p.name for p in (d / "out" / "figures").glob("*.png"))
    if os.environ.get("STAGE2_KEEP") and vary:      # optional: keep the synthetic figures to eyeball the layout
        shutil.copytree(d / "out" / "figures", os.environ["STAGE2_KEEP"], dirs_exist_ok=True)
    check(f"{label}: 12 figures saved (quality chart + charts 1-11)", len(figs) == 12, str(len(figs)))
    c = ns["train_df"]["label"].value_counts()
    m = re.search(r"Largest / smallest class = ([\d.]+)", logs["# Facts for Chart 1 (computed)"])
    check(f"{label}: imbalance ratio printed equals the real ratio", m and abs(float(m.group(1)) - c.max() / c.min()) < 0.01, f"{m.group(1) if m else None} vs {c.max() / c.min():.2f}")
    check(f"{label}: constant columns handled (no crash in heatmap/pair plot)", "Columns left out" in logs["# Facts for Chart 10 (computed)"])
    if not vary:
        check(f"{label}: facts say 'Distinct sizes: 1'", "Distinct sizes: 1" in logs["# Facts for Chart 7 (computed)"])
    else:
        check(f"{label}: several sizes reported", "Distinct sizes: 12" in logs["# Facts for Chart 7 (computed)"] or re.search(r"Distinct sizes: (\d+)", logs["# Facts for Chart 7 (computed)"]).group(1) != "1")

# ---- planted problems: ground truth known
d = tmp / "q"; build(d / "ds", {"Training": {c: 15 for c in CLASSES}, "Testing": {c: 8 for c in CLASSES}}, vary_size=True)
tr = sorted((d / "ds" / "Training" / "glioma").glob("*.jpg"))
for k in range(2): (d / "ds" / "Training" / "glioma" / f"corrupt_{k}.jpg").write_bytes(b"junk")
for k in range(3): shutil.copy(tr[k], d / "ds" / "Training" / "notumor" / f"dup_{k}.jpg")
for k in range(3, 5): shutil.copy(tr[k], d / "ds" / "Testing" / "glioma" / f"leak_{k}.jpg")
ns, logs = run(d / "ds", d / "out", True); q = json.load(open(d / "out" / "data_quality_report.json"))
check("quality report: 2 corrupt files", q["corrupt_removed"] == 2, str(q["corrupt_removed"]))
check("quality report: 2 leaked images removed from train/val", q["leaked_train_val_images_removed"] == 2, str(q["leaked_train_val_images_removed"]))
check("quality report: 3 duplicates removed", q["duplicates_removed"] == 3, str(q["duplicates_removed"]))
check("quality report: counts add up", q["images_found"] - 2 - 2 - 3 == q["images_after_cleaning"] == sum(q["per_split_after_cleaning"].values()), json.dumps(q))
check("summary cell reports 2 unreadable files", "Unreadable (corrupt) files: 2" in logs["# Dataset summary: every number below is computed from your files"])
check("test split untouched by cleaning", q["per_split_after_cleaning"]["test"] == 4 * 8 + 2, str(q["per_split_after_cleaning"]))

shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{sum(R)}/{len(R)} checks passed")