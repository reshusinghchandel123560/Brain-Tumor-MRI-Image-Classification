"""Streamlit app: Brain Tumor MRI classification (educational project, not a medical device).

Run locally:  streamlit run app.py
Needs the folder ./models/ produced by the notebook (best_model.keras, class_names.json, preprocessing_config.json, best_model_info.json).
"""
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from app_logic import (BundleError, UploadError, PredictionError, ALLOWED_EXTENSIONS, CONFIDENCE_EXPLANATION, LOW_CONFIDENCE, MAX_FILE_MB,
                       format_model_info, image_warnings, load_bundle, open_image, predict_image, pretty_class, result_notes,
                       validate_upload, version_warnings)

MODEL_DIR = Path(os.environ.get("BRAIN_MRI_MODELS", Path(__file__).parent / "models"))   # override for tests or other layouts
DISCLAIMER = ("**Educational project. Not a medical device and not a diagnosis.** The model only reports which class it favours for an image. "
              "Only a qualified clinician can interpret a scan. Never use this app to make decisions about a patient's care.")

st.set_page_config(page_title="Brain Tumor MRI Classifier", page_icon="🧠", layout="wide")


@st.cache_resource(show_spinner="Loading the model...")
def get_bundle():
    import tensorflow as tf                      # imported here so the page appears quickly
    bundle = load_bundle(MODEL_DIR, lambda p: tf.keras.models.load_model(p, compile=False))
    runtime = {"tensorflow": tf.__version__, "keras": getattr(tf.keras, "__version__", "")}
    return bundle, runtime


# ------------------------------------------------------------------ header and sidebar
st.title("🧠 Brain Tumor MRI Classifier")
st.caption("Upload a brain MRI image. The model reports which tumor class it favours and how strongly. Deep learning project: custom CNN vs transfer learning.")
st.warning(DISCLAIMER)

try:
    bundle, runtime = get_bundle()
except BundleError as e:
    st.error(str(e))
    st.stop()
except Exception as e:                           # noqa: BLE001 - last line of defence so the page never shows a raw traceback
    st.error("The model could not be started. Check that TensorFlow is installed and the model files are complete.")
    with st.expander("Technical details"):
        st.code(f"{type(e).__name__}: {e}")
    st.stop()

class_names, no_tumor = bundle["class_names"], bundle["no_tumor"]
for msg in version_warnings(bundle["manifest"], runtime):
    st.warning(msg)

with st.sidebar:
    st.header("How to use")
    st.markdown("1. Upload a JPG or PNG MRI slice.\n2. Read the predicted class and the confidence.\n3. Use **Start a new prediction** to clear the page.")
    st.divider()
    st.markdown(f"**Model:** {bundle['info'].get('best_model', 'unknown')}  \n**Classes:** {', '.join(pretty_class(c, no_tumor) for c in class_names)}")
    st.caption(f"Accepted: {', '.join(e.upper() for e in ALLOWED_EXTENSIONS)}, up to {MAX_FILE_MB} MB.")

if "uploader_id" not in st.session_state:
    st.session_state["uploader_id"] = 0

tab_predict, tab_model, tab_about = st.tabs(["Classify an image", "About the model", "How it works and limits"])

# ------------------------------------------------------------------ prediction tab
with tab_predict:
    file = st.file_uploader("Upload an MRI image", type=list(ALLOWED_EXTENSIONS), key=f"uploader_{st.session_state['uploader_id']}")
    if file is None:
        st.info("Waiting for an image. It is resized automatically; nothing is stored.")
    else:
        try:
            validate_upload(file.name, file.size)
            image = open_image(file)
            pred = None
            with st.spinner("Analysing..."):
                pred = predict_image(bundle["model"], image, class_names, bundle["img_size"], bundle["resize_mode"])
        except (UploadError, PredictionError) as e:
            st.error(str(e))
        except Exception as e:                   # noqa: BLE001
            st.error("Something unexpected went wrong while analysing this image.")
            with st.expander("Technical details"):
                st.code(f"{type(e).__name__}: {e}")
        else:
            left, right = st.columns(2)
            with left:
                st.image(image, caption=f"Uploaded image ({image.size[0]}x{image.size[1]} px)")
                for w in image_warnings(image, bundle["resize_mode"]):
                    st.warning(w)
            with right:
                st.metric("Class the model favours", pretty_class(pred.label, no_tumor))
                st.metric("Model confidence", f"{pred.confidence:.1%}", help=CONFIDENCE_EXPLANATION)
                st.progress(min(max(pred.confidence, 0.0), 1.0))
                for level, text in result_notes(pred, no_tumor):
                    (st.warning if level == "warning" else st.info)(text)
                with st.expander("What does confidence mean?"):
                    st.markdown(CONFIDENCE_EXPLANATION)
            st.subheader("Model confidence for every class")
            table = pd.DataFrame({"Class": [pretty_class(c, no_tumor) for c in class_names], "Model confidence": [pred.probabilities[c] for c in class_names]}).set_index("Class")
            st.bar_chart(table)
            st.dataframe(table.style.format("{:.2%}"))
            st.caption("This is a research demonstration, not a diagnosis.")
    if st.button("Start a new prediction"):
        st.session_state["uploader_id"] += 1
        st.rerun()

# ------------------------------------------------------------------ model tab
with tab_model:
    rows = format_model_info(bundle["info"])
    if rows:
        st.table(pd.DataFrame(rows, columns=["Item", "Value"]).astype(str).set_index("Item"))
    else:
        st.info("No model details found (best_model_info.json is missing).")
    st.caption(f"Preprocessing: {bundle['img_size'][0]}x{bundle['img_size'][1]} pixels, RGB, resize mode '{bundle['resize_mode']}'. Identical to the preprocessing used for training.")

# ------------------------------------------------------------------ about tab
with tab_about:
    st.markdown(f"""
**How it works.** The image is converted to RGB, resized to {bundle['img_size'][0]}x{bundle['img_size'][1]} pixels with the same function used in training, and passed to a convolutional neural network.
The network returns one score per class; the scores add up to 100%.

**Limits you should know.**
- The model was trained on one public dataset of 2D slices. It may not work on images from other scanners, hospitals or imaging planes.
- It cannot tell whether an image is a brain MRI at all. A photo of anything else still gets an answer.
- Confidence below {LOW_CONFIDENCE:.0%} is flagged, but high confidence does not make a result correct.
- It was not clinically validated and is not approved for medical use.

{DISCLAIMER}
""")
