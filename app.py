from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from wastesort.config import CLASSES, NICE_NAMES
from wastesort.infer import WasteSorter


ROOT = Path(__file__).resolve().parent
CHECKPOINTS = {
    "Detector": ROOT / "weights" / "detector.pt",
    "Classifier": ROOT / "weights" / "classifier.pt",
}
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

st.set_page_config(page_title="EcoSort AI", page_icon="♻️", layout="wide")

st.markdown(
    """
    <style>
    :root { color-scheme: dark; }
    .stApp { background: #0B0B0B; color: #fff; }
    [data-testid="stSidebar"] { background: #171717; }
    .hero { padding: 2.2rem 2.4rem; border: 1px solid #3a2b1c; border-radius: 18px;
            background: linear-gradient(120deg,#171717 55%,#2b1a0d); margin-bottom: 1.4rem; }
    .brand { color:#FF9933; font-size:1rem; font-weight:700; letter-spacing:.12em; }
    .hero h1 { color:white; margin:.4rem 0; font-size:2.6rem; }
    .hero p, .muted { color:#B3B3B3; }
    .stButton > button[kind="primary"] { background:#FF9933; border-color:#FF9933; color:#111; font-weight:700; }
    .stButton > button[kind="primary"]:hover { background:#FFB347; border-color:#FFB347; color:#111; }
    div[data-testid="stMetric"] { background:#171717; border:1px solid #333; padding:1rem; border-radius:12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading EcoSort AI models…")
def load_sorter() -> WasteSorter:
    missing = [str(path) for path in CHECKPOINTS.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required model checkpoint(s) not found: " + ", ".join(missing))
    return WasteSorter(detector=str(CHECKPOINTS["Detector"]), classifier=str(CHECKPOINTS["Classifier"]))


def image_to_bgr(upload) -> np.ndarray:
    if upload is None:
        raise ValueError("Choose or capture an image first.")
    suffix = upload.name.rsplit(".", 1)[-1].lower() if "." in upload.name else ""
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Use a JPG, JPEG, PNG, or WEBP image.")
    try:
        rgb = np.asarray(Image.open(io.BytesIO(upload.getvalue())).convert("RGB"))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("That file could not be read as an image. Try another file.") from exc
    if rgb.size == 0:
        raise ValueError("The selected image is empty.")
    return np.ascontiguousarray(rgb[:, :, ::-1])


st.markdown(
    '<section class="hero"><div class="brand">♻ ECOSORT AI</div>'
    '<h1>Smart Waste Sorting Assistant</h1>'
    '<p>Identify glass bottles, paper cups, plastic bottles, and metal cans with a two-stage computer vision model.</p>'
    '</section>',
    unsafe_allow_html=True,
)
st.markdown("### Get started")
st.markdown('<p class="muted">Upload a photo or take one with your camera. Keep waste items visible and well lit, then run the sorter.</p>', unsafe_allow_html=True)

source = st.radio("Image source", ["Upload an image", "Take a photo"], horizontal=True, label_visibility="collapsed")
upload = st.file_uploader("Choose a JPG, PNG, or WEBP image", type=sorted(ALLOWED_EXTENSIONS), key="upload") if source == "Upload an image" else st.camera_input("Capture waste")

preview_col, action_col = st.columns([1.35, 1])
image_bgr = None
if upload is not None:
    try:
        image_bgr = image_to_bgr(upload)
        with preview_col:
            st.image(image_bgr[:, :, ::-1], caption="Image to analyze", use_container_width=True)
    except ValueError as exc:
        st.error(str(exc))

with action_col:
    st.markdown("#### How it works")
    st.markdown("1. The detector locates waste objects.\n2. The classifier labels each detected object.\n3. Review the annotated image and category counts.")
    st.caption("Categories: " + " · ".join(NICE_NAMES))
    run = st.button("Analyze image", type="primary", use_container_width=True, disabled=image_bgr is None)
    if st.button("Clear image and results", use_container_width=True):
        st.session_state.pop("prediction", None)
        st.session_state.pop("prediction_error", None)
        st.rerun()

if run and image_bgr is not None:
    try:
        with st.spinner("Detecting and classifying waste…"):
            result = load_sorter().predict(image_bgr)
        st.session_state["prediction"] = result
        st.session_state.pop("prediction_error", None)
    except Exception as exc:
        st.session_state.pop("prediction", None)
        st.session_state["prediction_error"] = str(exc)

if st.session_state.get("prediction_error"):
    st.error("EcoSort AI could not complete the prediction. " + st.session_state["prediction_error"])

result = st.session_state.get("prediction")
if result:
    st.divider()
    st.subheader("Prediction results")
    objects = result["objects"]
    m1, m2 = st.columns(2)
    m1.metric("Detected objects", len(objects))
    m2.metric("Categories found", sum(count > 0 for count in result["counts"].values()))
    if not objects:
        st.info("No waste objects were detected in this image. Try another image with clearly visible waste.")
        st.image(result["image"][:, :, ::-1], caption="Detector output", use_container_width=True)
    else:
        left, right = st.columns([1.2, 1])
        with left:
            st.image(result["image"][:, :, ::-1], caption="Detected objects", use_container_width=True)
        with right:
            st.markdown("#### Category counts")
            for i, category in enumerate(CLASSES):
                count = result["counts"].get(category, 0)
                if count:
                    st.markdown(f"**{NICE_NAMES[i]}** · {count}")
            st.markdown("#### Object details")
            for idx, item in enumerate(objects, start=1):
                title = NICE_NAMES[item["class_id"]]
                with st.expander(f"{idx}. {title} — {item['confidence']:.1%}"):
                    st.write(f"Classification confidence: **{item['confidence']:.1%}**")
                    st.write(f"Detector confidence: **{item['detector_score']:.1%}**")
                    st.write(f"Bounding box (left, top, right, bottom): `{item['box']}`")

st.markdown('<p class="muted" style="text-align:center;padding:2rem 0 1rem">EcoSort AI · Local inference on your device</p>', unsafe_allow_html=True)
