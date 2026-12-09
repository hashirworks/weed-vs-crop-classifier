"""Demo: upload a seedling photo and the model says CROP or WEED."""
import json
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps

from train import CLASSES, build_model, normalize, prepare_image

HERE = Path(__file__).parent
MODEL_FILES = {"EfficientNet-B0 (best model)": ("efficientnet_b0", "best_model.pt"),
               "Custom CNN (our small model)": ("custom_cnn", "custom_cnn.pt")}


@st.cache_resource
def load_model(kind, file):
    """Load the trained weights once, not on every click."""
    model = build_model(kind, pretrained=False)
    model.load_state_dict(torch.load(HERE / "models" / file, map_location="cpu"))
    return model.eval()


def photo_name(path):
    """CROP_Common_wheat_1a2b3c.png -> Common wheat (1a2b3c)"""
    middle, number = path.stem.split("_", 1)[1].rsplit("_", 1)
    return f"{middle.replace('_', ' ')} ({number})"


def predict(model, image):
    x = torch.from_numpy(np.array(prepare_image(image))).permute(2, 0, 1)   # same steps as training
    with torch.no_grad():
        return model(normalize(x).unsqueeze(0)).softmax(1)[0].tolist()   # [weed, crop]


st.set_page_config(page_title="Weed vs Crop", page_icon="🌱", layout="centered")
st.title("🌱 Weed vs Crop")
st.write("Upload a photo of **one young plant seen from above**. "
         "The model says if it is a **CROP** or a **WEED**.")

choice = st.selectbox("Model", list(MODEL_FILES))
source = st.radio("Photo", ["Use a test photo", "Upload my own photo"], horizontal=True)

image, true_label = None, None
if source == "Use a test photo":
    files = sorted((HERE / "demo_images").glob("*.png"))
    pick = st.selectbox("Test photos (the model never trained on these)", files,
                        format_func=photo_name)
    if pick:
        image, true_label = Image.open(pick), pick.name.split("_")[0]
else:
    upload = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg"])
    if upload:
        try:
            image = ImageOps.exif_transpose(Image.open(upload))
            image.load()
        except Exception:
            st.error("This file is not a readable image. Please choose another one.")
            image = None

if image is not None:
    left, right = st.columns(2)
    left.image(image.convert("RGB"), caption="Input photo", width="stretch")
    kind, file = MODEL_FILES[choice]
    weed, crop = predict(load_model(kind, file), image)
    label = CLASSES[int(crop > 0.5)]
    with right:
        if label == "CROP":
            st.success(f"## CROP\nConfidence: {crop:.1%}")
        else:
            st.error(f"## WEED\nConfidence: {weed:.1%}")
        st.progress(crop, text=f"Crop: {crop:.1%}")
        st.progress(weed, text=f"Weed: {weed:.1%}")
        if true_label:
            st.write(f"True answer: **{true_label}** — " + ("✅ correct" if true_label == label else "❌ wrong"))

results_file = HERE / "results" / "results.json"
if results_file.exists():
    results = json.loads(results_file.read_text())
    run = "custom_cnn" if MODEL_FILES[choice][0] == "custom_cnn" else results["best_run"]
    test = results["runs"][run]["test"]
    st.caption(f"This model on {sum(map(sum, test['confusion_matrix']))} unseen test photos: "
               f"accuracy {test['accuracy']:.1%}, macro-F1 {test['macro_f1']:.1%}.")

st.info("Student project. It only knows 12 seedling types (maize, wheat, sugar beet and 9 weeds). "
        "It will answer even for other pictures, so do not use it for real farming decisions.")
