import base64
import io
import os

import streamlit as st
from PIL import Image, ImageOps

from detector import load_detector, predict

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "best_openfake_resnet18_final.pth")
STYLE_PATH = os.path.join(APP_DIR, "style.css")
UNCERTAIN_BAND = 0.10          # probabilities between 40% and 60% are shown as "uncertain"

st.set_page_config(page_title="AIDetect - AI Image Detector", page_icon="🔍", layout="wide")


def load_css(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_css(STYLE_PATH)


@st.cache_resource
def get_model():
    return load_detector(MODEL_PATH)


def preview_html(img):
    """Small JPEG copy of the image, only for showing it on the page (not used for the prediction)."""
    thumb = img.copy()
    thumb.thumbnail((900, 900))
    buf = io.BytesIO()
    thumb.save(buf, "JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f'<div class="preview"><img src="data:image/jpeg;base64,{b64}"><span class="badge">IMAGE PREVIEW</span></div>'


def take_file(key):
    """Remember the file picked in an uploader, then give the uploaders fresh (empty) keys."""
    f = st.session_state.get(key)
    if f is not None:
        st.session_state.current = {"name": f.name, "data": f.getvalue()}
        st.session_state.uploader_id += 1


def reset_all():
    """Clear the current image and go back to the start screen."""
    st.session_state.current = None
    st.session_state.uploader_id += 1


if "uploader_id" not in st.session_state:
    st.session_state.uploader_id = 0
if "current" not in st.session_state:
    st.session_state.current = None
UPLOADER_KEY = f"uploader_{st.session_state.uploader_id}"
ANOTHER_KEY = f"another_{st.session_state.uploader_id}"
IMAGE_TYPES = ["jpg", "jpeg", "png", "webp"]


# ---------------------------------------------------------------- sidebar (must stay)
with st.sidebar:
    st.header("About")
    st.write(
        "ResNet18 (transfer learning) trained on a subset of the OpenFake dataset. "
        "Accuracy on its held-out test set: about **72%**."
    )
    st.subheader("Limitations")
    st.markdown(
        "- The result is an **estimate, not proof**.\n"
        "- Works best on **original image files**. Screenshots, heavily compressed images and "
        "photos of screens or prints are less reliable.\n"
        "- Subtle AI edits of real photos (for example a changed face) are very hard to detect.\n"
        "- Images from AI tools it has not seen may be misclassified."
    )


# ---------------------------------------------------------------- nav bar
with st.container(key="nav"):
    c_brand, c_how, c_priv = st.columns([8, 1.3, 1.3], vertical_alignment="center")
    with c_brand:
        st.markdown('<div class="brand"><div class="logo">AI</div>AIDetect</div>', unsafe_allow_html=True)
    with c_how:
        with st.popover("How it works"):
            st.markdown(
                "The image is resized to 224×224 and passed through a ResNet18 model trained on the "
                "OpenFake dataset. It outputs the probability that the image is AI-generated.\n\n"
                "Test accuracy is about **72%**, so results are **estimates, not proof**."
            )
    with c_priv:
        with st.popover("Privacy first"):
            st.markdown(
                "Everything runs **locally** on this computer. Uploaded images are not saved and are "
                "never sent to any external service."
            )

# ---------------------------------------------------------------- hero
st.markdown(
    """
<div class="hero">
  <div class="tag">IMAGE AUTHENTICITY CHECKER</div><br>
  <h1>Is this image<br>made by AI?</h1>
  <p>Upload an image and get a quick authenticity analysis.</p>
</div>
""",
    unsafe_allow_html=True,
)

if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found: {os.path.basename(MODEL_PATH)}. Put it in the same folder as app.py.")
    st.stop()

model, device = get_model()

current = st.session_state.current


def upload_card():
    with st.container(border=True, key="upload_card"):
        st.markdown(
            '<p class="card-title">Start with an image</p>'
            '<p class="card-sub">Drop a file here, or browse your device</p>',
            unsafe_allow_html=True,
        )
        st.file_uploader("Choose an image to analyze", type=IMAGE_TYPES, key=UPLOADER_KEY,
                         on_change=take_file, args=(UPLOADER_KEY,), label_visibility="collapsed")
        st.markdown('<p class="card-note">Your image stays on your device</p>', unsafe_allow_html=True)


# ---------------------------------------------------------------- main area
if current is None:
    _, mid, _ = st.columns([1, 1.45, 1])
    with mid:
        upload_card()
else:
    left, right = st.columns([1, 1.3], gap="small")
    with left:
        upload_card()

if current is not None:
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(current["data"]))).convert("RGB")
    except Exception:
        st.session_state.current = None
        st.error("This file could not be read as an image. Please try another one.")
        st.stop()

    with st.spinner("Analyzing..."):
        label, p_fake = predict(model, image, device)

    p_real = 1 - p_fake
    if abs(p_fake - 0.5) < UNCERTAIN_BAND:
        chip = f'<span class="chip chip-unc">UNCERTAIN (leaning {label})</span>'
        extra = ('<div class="unc-msg">The model is not confident (between 40% and 60%). '
                 'Treat this as no clear answer.</div>')
    elif label.startswith("FAKE"):
        chip, extra = f'<span class="chip chip-fake">{label}</span>', ""
    else:
        chip, extra = f'<span class="chip chip-real">{label}</span>', ""

    with right:
        with st.container(border=True, key="result_card"):
            size_mb = len(current["data"]) / (1024 * 1024)
            st.markdown(
                f"""
<p class="card-title">Analysis preview</p>
<p class="card-sub">{current["name"]} · {size_mb:.1f} MB</p>
<div class="result-grid">
  {preview_html(image)}
  <div class="score">   
    {chip}
    <div class="num">{p_fake * 100:.1f}%</div>
    <div class="lbl red">Likely AI-generated</div>
    <div class="bar"><span style="width:{p_fake * 100:.1f}%; background:var(--red)"></span></div>
    <div class="num sm">{p_real * 100:.1f}%</div>
    <div class="lbl green">Likely human-made</div>
    <div class="bar"><span style="width:{p_real * 100:.1f}%; background:var(--green)"></span></div>
    {extra}
  </div>
</div>
<div class="card-foot"></div>
""",
                unsafe_allow_html=True,
            )
            f1, f_reset, f2 = st.columns([1.2, 0.5, 1.1], vertical_alignment="center")
            with f1:
                st.markdown('<span class="done">Analysis complete</span>', unsafe_allow_html=True)
            with f_reset:
                st.button("↺ Reset", key="reset_btn", on_click=reset_all)
            with f2:
                # a small file picker styled as a link: clicking it opens the file dialog directly
                with st.container(key="another_box"):
                    st.file_uploader("Analyze another image", type=IMAGE_TYPES, key=ANOTHER_KEY,
                                     on_change=take_file, args=(ANOTHER_KEY,), label_visibility="collapsed")

    st.markdown(
        '<div class="notice"><b>This is a model estimate, not proof</b> of whether an image is real or '
        "AI-generated. The model is about <b>72% accurate</b> on its test set, so it can be wrong.</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------- footer
st.markdown(
    '<div class="footer"><span>AIDetect · IMAGE AUTHENTICITY</span>'
    "<span>AI detection is an estimate, not a guarantee.</span></div>",
    unsafe_allow_html=True,
)
