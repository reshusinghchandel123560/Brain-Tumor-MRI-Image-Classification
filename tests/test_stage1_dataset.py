"""Stage 1 test: runs the notebook's own setup + dataset-loading cells against SYNTHETIC datasets.

What this proves: the loading / splitting / quality-check logic behaves correctly on many folder layouts.
What it does NOT prove: anything about the real MRI dataset, or TensorFlow behaviour.
TensorFlow and tqdm are replaced by stubs because only the data code is under test.

Run from the project root:   python tests/test_stage1_dataset.py
"""
import os, sys, json, shutil, tempfile, types, hashlib, contextlib, io
from pathlib import Path
from unittest.mock import MagicMock
import numpy as np
from PIL import Image

os.environ["MPLBACKEND"] = "Agg"
ROOT = Path(__file__).resolve().parents[1]
NB = json.load(open(ROOT / "notebook" / "Brain_Tumor_MRI_Classification.ipynb"))

# ---- stubs for libraries that are not under test ----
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
    assert len(hits) == 1, prefix
    return "".join(hits[0]["source"])
CONFIG, LOADER, VERIFY = cell("# Import Libraries"), cell("# Locate the dataset"), cell("# Dataset verification report")
SCAN, WRANGLE = cell("# Dataset Info: one pass"), cell("# Make the dataset analysis ready")

# ---- synthetic data helpers ----
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
_counter = [0]
def write_img(path, ext=".jpg"):
    _counter[0] += 1
    rng = np.random.default_rng(_counter[0])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rng.integers(0, 255, (32, 40), dtype=np.uint8)).save(str(path) + "" if str(path).endswith(ext) else str(path) + ext)

def build(root, layout, n=12, classes=CLASSES):
    root = Path(root)
    for split in layout:
        for c in classes:
            for k in range(n):
                write_img(root / split / c / f"{split}_{c}_{k}.jpg")
    return root

def run(cells, env=None, over=None, cwd=None):
    """Execute notebook cells in a fresh namespace. env = environment variables, over = config overrides."""
    old_env, old_cwd = dict(os.environ), os.getcwd()
    os.environ.update(env or {}); cwd and os.chdir(cwd)
    ns = {"display": lambda x: print(x), "__name__": "__main__"}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(CONFIG, ns); ns.update(over or {})
            for c in cells:
                exec(c, ns)
    finally:
        os.environ.clear(); os.environ.update(old_env); os.chdir(old_cwd)
    return ns

RESULTS = []
def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail)); print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))

def raises(cells, text, **kw):
    try:
        run(cells, **kw)
    except Exception as e:
        return text.lower() in str(e).lower(), f"{type(e).__name__}: {str(e)[:90]}"
    return False, "no error raised"

tmp = Path(tempfile.mkdtemp(prefix="stage1_"))
def fresh(name):
    p = tmp / name; p.mkdir(); return p

# ---------------------------------------------------------------- S1: Training / Testing layout (+ hidden junk folder)
d = fresh("s1"); data = build(d / "ds", ["Training", "Testing"], n=12)
write_img(data / "__MACOSX" / "Training" / "glioma" / "junk.jpg"); write_img(data / "__MACOSX" / "Training" / "notumor" / "junk.jpg")
ns = run([LOADER, VERIFY], env={"BRAIN_MRI_DATA": str(data), "BRAIN_MRI_OUT": str(d / "out")})
df = ns["df"]; c = df.groupby("split").size().to_dict()
check("S1 layout Training/Testing: test=48, train+val=48, val about 15% of train", c["test"] == 48 and c["train"] + c["val"] == 48 and 6 <= c["val"] <= 9, str(c))
check("S1 test split == the dataset's own Testing folder", set(df[df.split == "test"].rel_path) == {p for p in df.rel_path if p.startswith("Testing")})
check("S1 hidden __MACOSX folder ignored", not df.rel_path.str.contains("__MACOSX").any())
check("S1 4 classes found", sorted(df.label.unique()) == CLASSES)
check("S1 no file in two splits", df.rel_path.is_unique)
check("S1 manifest saved", (d / "out" / "splits_manifest.csv").exists())
check("S1 validation carved from train only (stratified)", df[df.split == "val"].rel_path.str.startswith("Training").all() and set(df[df.split == "val"].label) == set(CLASSES))

# ---------------------------------------------------------------- S2: train / valid / test layout
d = fresh("s2"); data = build(d / "ds", ["train", "valid", "test"], n=10)
df = run([LOADER], env={"BRAIN_MRI_DATA": str(data), "BRAIN_MRI_OUT": str(d / "out")})["df"]
check("S2 layout train/valid/test used as is", df.groupby("split").size().to_dict() == {"test": 40, "train": 40, "val": 40})

# ---------------------------------------------------------------- S3: no test folder
d = fresh("s3"); data = build(d / "ds", ["train"], n=20)
ok, det = raises([LOADER], "no test folder", env={"BRAIN_MRI_DATA": str(data), "BRAIN_MRI_OUT": str(d / "o1")})
check("S3 missing test folder -> stops with clear error", ok, det)
df = run([LOADER], env={"BRAIN_MRI_DATA": str(data), "BRAIN_MRI_OUT": str(d / "o2")}, over={"ALLOW_CREATE_TEST_SPLIT": True})["df"]
check("S3 with ALLOW_CREATE_TEST_SPLIT: test + val created", set(df.split) == {"train", "val", "test"} and (df.split == "test").sum() == 12, str(df.groupby("split").size().to_dict()))

# ---------------------------------------------------------------- S4: single unsplit folder
d = fresh("s4"); data = build(d / "ds", ["all_images"], n=20)
ok, det = raises([LOADER], "no train/test folders", env={"BRAIN_MRI_DATA": str(data), "BRAIN_MRI_OUT": str(d / "o1")})
check("S4 unsplit dataset -> stops with clear error", ok, det)
df = run([LOADER], env={"BRAIN_MRI_DATA": str(data), "BRAIN_MRI_OUT": str(d / "o2")}, over={"ALLOW_CREATE_TEST_SPLIT": True})["df"]
check("S4 unsplit + flag: 3 stratified splits", set(df.split) == {"train", "val", "test"} and all(df[df.split == s].label.nunique() == 4 for s in ("train", "val", "test")))

# ---------------------------------------------------------------- S5: class mismatch between splits
d = fresh("s5"); data = build(d / "ds", ["Training"], n=10); build(d / "ds", ["Testing"], n=10, classes=CLASSES[:3])
ok, det = raises([LOADER], "differ between splits", env={"BRAIN_MRI_DATA": str(data), "BRAIN_MRI_OUT": str(d / "out")})
check("S5 class folders differ between splits -> stops", ok, det)

# ---------------------------------------------------------------- S6: manifest keeps the split frozen
d = fresh("s6"); data = build(d / "ds", ["Training", "Testing"], n=15); env = {"BRAIN_MRI_DATA": str(data), "BRAIN_MRI_OUT": str(d / "out")}
a = run([LOADER], env=env)["df"]; b = run([LOADER], env=env, over={"SEED": 7, "VAL_FRACTION": 0.15})["df"]
same = a.set_index("rel_path").split.equals(b.set_index("rel_path").split.reindex(a.set_index("rel_path").index))
check("S6 second run with another seed reuses the saved split", same)
victim = next(data.glob("Training/glioma/*.jpg")); victim.unlink()
ok, det = raises([LOADER], "differ from the saved split manifest", env=env)
check("S6 dataset changed after manifest -> stops (test set protected)", ok, det)

# ---------------------------------------------------------------- S7: dataset auto-discovery (local mode)
d = fresh("s7"); proj = d / "proj"; (proj / "data").mkdir(parents=True)
ok, det = raises([LOADER], "dataset folder not found", cwd=proj, env={"BRAIN_MRI_OUT": str(d / "o0")})
check("S7 no dataset anywhere -> clear instructions", ok, det)
build(proj / "data" / "brain_mri", ["Training", "Testing"], n=6)
df = run([LOADER], cwd=proj, env={"BRAIN_MRI_OUT": str(d / "o1")})["df"]
check("S7 single dataset in ./data found automatically", len(df) == 48 and (df.split == "test").sum() == 24, str(len(df)))
build(proj / "data" / "other_copy", ["Training", "Testing"], n=6)
ok, det = raises([LOADER], "", cwd=proj, env={"BRAIN_MRI_OUT": str(d / "o2")})
check("S7 two datasets -> stops instead of guessing", ok, det)
ok, det = raises([LOADER], "does not exist", env={"BRAIN_MRI_DATA": str(d / "nope"), "BRAIN_MRI_OUT": str(d / "o3")})
check("S7 wrong DATA_ROOT -> clear error", ok, det)

# ---------------------------------------------------------------- S8: smoke-test mode
d = fresh("s8"); data = build(d / "ds", ["Training", "Testing"], n=40)
ns = run([LOADER], env={"BRAIN_MRI_DATA": str(data), "BRAIN_MRI_OUT": str(d / "out")}, over={"QUICK_RUN": True, "QUICK_IMAGES_PER_CLASS": 5})
df = ns["df"]
check("S8 QUICK_RUN keeps <= 5 images per split/class", df.groupby(["split", "label"]).size().max() <= 5 and set(df.split) == {"train", "val", "test"})
check("S8 QUICK_RUN writes to a separate _smoke folder, no manifest", ns["OUT_DIR"].endswith("_smoke") and not (d / "out" / "splits_manifest.csv").exists())

# ---------------------------------------------------------------- S9: corrupt files, duplicates, leakage
d = fresh("s9"); data = build(d / "ds", ["Training", "Testing"], n=15); env = {"BRAIN_MRI_DATA": str(data), "BRAIN_MRI_OUT": str(d / "out")}
tr = sorted(data.glob("Training/glioma/*.jpg"))
for k in range(2): (data / "Training" / "glioma" / f"corrupt_{k}.jpg").write_bytes(b"not an image")          # 2 corrupt
for k in range(3): shutil.copy(tr[k], data / "Training" / "notumor" / f"dup_of_glioma_{k}.jpg")                # 3 duplicates inside train
for k in range(3, 5): shutil.copy(tr[k], data / "Testing" / "glioma" / f"leak_{k}.jpg")                         # 2 leaked into test
ns = run([LOADER, SCAN], env=env); df = ns["df"]
check("S9 corrupt images detected", (~df.ok).sum() == 2, str((~df.ok).sum()))
groups = df.groupby("md5")["split"].agg(set)
test_leaks = groups[groups.apply(lambda s: "test" in s and len(s) > 1)]
check("S9 leakage detected: identical image in test AND train/val (2 planted)", len(test_leaks) == 2, str(len(test_leaks)))
check("S9 notebook's own leakage count also sees train/val duplicates (>= 2)", (groups.apply(len) > 1).sum() >= 2, str((groups.apply(len) > 1).sum()))
check("S9 duplicates detected", df.md5.duplicated().sum() >= 5, str(df.md5.duplicated().sum()))
before_test = (df.split == "test").sum()
ns = run([LOADER, SCAN, WRANGLE], env=env); out = ns["df"]
test_after = (out.split == "test").sum()
check("S9 cleaning: corrupt removed", out.ok.all() and len(out) < len(df))
check("S9 cleaning: leaked images removed from train/val, test untouched", test_after == before_test and not (out[out.split != "test"].md5.isin(set(out[out.split == "test"].md5))).any(), f"test {before_test}->{test_after}")
check("S9 cleaning: no duplicates remain", out.md5.is_unique)
check("S9 class_names.json saved", json.load(open(Path(ns["OUT_DIR"]) / "models" / "class_names.json")) == CLASSES)

shutil.rmtree(tmp, ignore_errors=True)
passed = sum(r[1] for r in RESULTS)
print(f"\n{passed}/{len(RESULTS)} checks passed")
# pytest must be allowed to collect this module.