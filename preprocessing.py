"""Shared image preprocessing for the Brain Tumor MRI project.

The notebook (training, validation, testing) and the Streamlit app (inference) must turn an image file into model input
in EXACTLY the same way. This file is the single source of truth: the notebook contains a copy of the code below the
`_BILINEAR` line, and tests/test_stage3_preprocessing.py checks that the two copies are identical.

Output: a uint8 array of shape (height, width, 3), pixel values 0-255.
Scaling to 0-1 or -1..1 is NOT done here: each model does it inside itself (see MODEL_SCALING in the notebook).
"""
import numpy as np
from PIL import Image

_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR


def preprocess_pil(im, size=(224, 224), mode="squash"):
    """Turn any PIL image into a (height, width, 3) uint8 array.

    mode="squash": stretch the image to `size` (aspect ratio may change).
    mode="pad":    keep the aspect ratio and fill the remaining area with black (MRI background is black).
    """
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):      # 16-bit or float scans: stretch to 0-255 (a plain convert would clip)
        a = np.asarray(im, dtype="float32")
        a = (a - a.min()) / max(float(a.max() - a.min()), 1e-6) * 255.0
        im = Image.fromarray(a.astype("uint8"))
    im = im.convert("RGB")                                   # grayscale MRI is copied to 3 identical channels
    th, tw = size
    if mode == "pad":
        s = min(tw / im.width, th / im.height)
        nw, nh = max(1, round(im.width * s)), max(1, round(im.height * s))
        im = im.resize((nw, nh), _BILINEAR)
        canvas = Image.new("RGB", (tw, th), (0, 0, 0))
        canvas.paste(im, ((tw - nw) // 2, (th - nh) // 2))
        im = canvas
    elif mode == "squash":
        im = im.resize((tw, th), _BILINEAR)
    else:
        raise ValueError(f"Unknown resize mode: {mode!r} (use 'squash' or 'pad')")
    return np.asarray(im, dtype="uint8")
