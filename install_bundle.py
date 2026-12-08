"""Copy the deployable files from the notebook's output folder into models/ so the Streamlit app can use them.

Usage (project root, after the notebook has finished):   python install_bundle.py [path/to/outputs]
Default source: outputs/models  (where the notebook saves when run on your computer).
Only the files the app needs are copied (not the other three trained models), which keeps the GitHub repository small.
"""
import shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NEEDED = ["best_model.keras", "class_names.json"]
OPTIONAL = ["preprocessing_config.json", "best_model_info.json", "bundle_manifest.json"]


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs"
    src = out / "models" if (out / "models").is_dir() else out
    missing = [f for f in NEEDED if not (src / f).is_file()]
    if missing:
        sys.exit(f"Not found in {src}: {', '.join(missing)}. Run the whole notebook first (section 9 creates the bundle).")
    dest = ROOT / "models"
    dest.mkdir(exist_ok=True)
    for f in NEEDED + OPTIONAL:
        if (src / f).is_file():
            shutil.copy2(src / f, dest / f)
            print("copied", f)
    print(f"\nDone. Start the app with:  streamlit run app.py")


if __name__ == "__main__":
    main()
