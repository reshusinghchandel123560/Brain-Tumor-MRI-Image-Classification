"""Run every automated test. Usage (project root):  python tests/run_all.py
The tests use synthetic images and fake models, so they check the code's logic, not real accuracy.
Exit code 0 only if every check in every suite passed."""
import re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITES = [
    "test_stage1_dataset.py",         # dataset loading, splits, manifest, leakage / duplicate / corrupt detection
    "test_stage2_eda.py",             # cleaning and EDA cells
    "test_stage3_preprocessing.py",   # shared preprocessing, class weights, identical input in notebook and app
    "test_stage4_training_eval.py",   # training loop, metrics, validation-based model selection
    "test_stage5_bundle.py",          # model bundle files, checksums, corruption checks
    "test_stage6_app.py",             # app logic and app.py behaviour
    "test_dependencies.py",           # every imported library is listed in a requirements file
]
all_ok = True
for name in SUITES:
    p = subprocess.run([sys.executable, str(ROOT / "tests" / name)], cwd=ROOT, capture_output=True, text=True)
    m = re.search(r"(\d+)/(\d+) checks passed", p.stdout)
    ok, n = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    good = p.returncode == 0 and n > 0 and ok == n
    all_ok &= good
    print(f"{'PASS' if good else 'FAIL'}  {name}: {ok}/{n}")
    if not good:
        print(p.stdout[-1500:], p.stderr[-1500:])
sys.exit(0 if all_ok else 1)
