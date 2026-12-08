"""Dependency test: every third-party library the code imports must be listed in the matching requirements file.
Static check only (no network, no installation): it cannot prove that the pinned versions install or work together.
Run from the project root:   python tests/test_dependencies.py"""
import ast, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
R = []
def check(name, cond, detail=""):
    R.append(bool(cond)); print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))

DIST = {"PIL": "pillow", "sklearn": "scikit-learn", "tensorflow": "tensorflow-cpu", "yaml": "pyyaml", "cv2": "opencv-python", "pptx": "python-pptx"}
ALIASES = {"tensorflow-cpu": {"tensorflow-cpu", "tensorflow"}}
SKIP = {"google"}            # google.colab only exists on Colab and is imported inside a guarded block
LOCAL = {"preprocessing", "app_logic"}
SPEC = re.compile(r"^[A-Za-z0-9_.\-]+(\[[\w,\-]+\])?(\s*(==|>=|<=|<|>|~=|!=)\s*[\w.*]+(\s*,\s*(==|>=|<=|<|>|~=|!=)\s*[\w.*]+)*)?$")

def read_reqs(path, seen=None):
    names, bad = set(), []
    for line in Path(path).read_text().splitlines():
        line = line.split("#")[0].strip()
        if not line: continue
        if line.startswith("-r "):
            n, b = read_reqs(Path(path).parent / line[3:].strip()); names |= n; bad += b; continue
        if not SPEC.match(line): bad.append(line)
        names.add(re.split(r"[\[<>=!~ ]", line)[0].lower().replace("_", "-"))
    return names, bad

def imports(source):
    mods = set()
    for n in ast.walk(ast.parse(source)):
        if isinstance(n, ast.Import): mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0: mods.add(n.module.split(".")[0])
    return {m for m in mods if m not in sys.stdlib_module_names and m not in SKIP and m not in LOCAL}

def missing(mods, have):
    out = []
    for m in sorted(mods):
        dist = DIST.get(m, m).lower().replace("_", "-")
        if not (ALIASES.get(dist, {dist}) & have): out.append(f"{m} (package: {dist})")
    return out

app_req, bad1 = read_reqs(ROOT / "requirements.txt"); train_req, bad2 = read_reqs(ROOT / "requirements-train.txt")
check("requirements files use valid specifiers", not bad1 and not bad2, str(bad1 + bad2))
app_mods = set()
for f in ("app.py", "app_logic.py", "preprocessing.py"): app_mods |= imports((ROOT / f).read_text())
m = missing(app_mods, app_req); check("every library the app imports is in requirements.txt", not m, f"app imports {sorted(app_mods)}; missing {m}")
tool_mods = set()
for f in sorted((ROOT / "tools").glob("*.py")): tool_mods |= imports(f.read_text())
m = missing(tool_mods, train_req); check("every library the tools import is in requirements-train.txt", not m, f"tools import {sorted(tool_mods)}; missing {m}")
nb = json.load(open(ROOT / "notebook" / "Brain_Tumor_MRI_Classification.ipynb"))
nb_mods = set()
for c in nb["cells"]:
    if c["cell_type"] == "code": nb_mods |= imports("\n".join(l for l in "".join(c["source"]).splitlines() if not l.lstrip().startswith(("!", "%"))))
m = missing(nb_mods, train_req); check("every library the notebook imports is in requirements-train.txt", not m, f"notebook imports {sorted(nb_mods)}; missing {m}")
check("the app does not need training-only libraries (no scikit-learn / seaborn / matplotlib imports in app files)", not (app_mods & {"sklearn", "seaborn", "matplotlib", "scipy"}))
check("requirements.txt tells the user to pin TensorFlow to the notebook's versions", "requirements_pins.txt" in (ROOT / "requirements.txt").read_text())
check("requirements-train.txt includes the app requirements", "-r requirements.txt" in (ROOT / "requirements-train.txt").read_text())
print(f"\n{sum(R)}/{len(R)} checks passed")