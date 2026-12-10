from pathlib import Path
import sys

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.surfaceguard.models import build_model

APP_TITLE = "SurfaceGuard AI"
IMAGE_H, IMAGE_W = 128, 800
CLASS_NAMES = ["Defect A", "Defect B", "Defect C", "Defect D"]
# RGB colors used only to visualize predicted regions.
CLASS_COLORS = np.array([
    [255, 75, 75],
    [255, 190, 55],
    [50, 210, 145],
    [75, 145, 255],
], dtype=np.uint8)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255.0
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255.0

st.set_page_config(page_title=APP_TITLE, page_icon="🔬", layout="wide")

@st.cache_resource(show_spinner="Loading trained SegFormer-B2 model…")
def load_model():
    # This checkpoint was saved with the Transformers 5.x SegFormer
    # state-dict layout (segformer.stages.*). Transformers 4.x uses
    # the older encoder.* layout and cannot strictly load these weights.
    import transformers
    from packaging.version import Version
    if Version(transformers.__version__) < Version("5.0.0"):
        raise RuntimeError(
            f"Incompatible Transformers version: {transformers.__version__}. "
            "This checkpoint requires Transformers >=5.0,<6. "
            "Run: pip install --upgrade 'transformers>=5.0,<6'"
        )
    torch.set_num_threads(min(4, os_cpu_count()))
    device = torch.device("cpu")
    model = build_model("segformer_b2", device=device, pretrained=False)
    checkpoint_path = ROOT / "best_segformer_b2.pth"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint

def os_cpu_count():
    import os
    return os.cpu_count() or 1

def preprocess(pil_image):
    gray = pil_image.convert("L").resize((IMAGE_W, IMAGE_H), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.uint8)
    x = torch.from_numpy(arr.copy()).unsqueeze(0).unsqueeze(0).float()
    x = x.expand(-1, 3, -1, -1)
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x.contiguous(), arr

@torch.inference_mode()
def predict(model, x, tta=True):
    flips = [(), (3,), (2,), (2, 3)] if tta else [()]
    prob_sum, cls_sum = 0.0, 0.0
    for dims in flips:
        xi = torch.flip(x, dims) if dims else x
        seg_logits, cls_logits = model(xi)
        probs = torch.sigmoid(seg_logits.float())
        if dims:
            probs = torch.flip(probs, dims)
        prob_sum = prob_sum + probs
        cls_sum = cls_sum + torch.sigmoid(cls_logits.float())
    return (prob_sum / len(flips))[0].cpu().numpy(), (cls_sum / len(flips))[0].cpu().numpy()

def make_overlay(gray, masks):
    rgb = np.repeat(gray[..., None], 3, axis=2).astype(np.float32)
    color_layer = np.zeros_like(rgb)
    occupied = masks.any(axis=0)
    for idx, color in enumerate(CLASS_COLORS):
        color_layer[masks[idx]] = color.astype(np.float32)
    rgb[occupied] = 0.48 * rgb[occupied] + 0.52 * color_layer[occupied]
    return np.clip(rgb, 0, 255).astype(np.uint8)

def main():
    st.title("🔬 SurfaceGuard AI")
    st.subheader("Industrial Surface Defect Segmentation")
    st.write(
        "Upload a grayscale industrial-surface image to identify and visualize "
        "four defect classes using the trained SegFormer-B2 model."
    )
    with st.expander("About this model", expanded=False):
        st.markdown(
            "- Architecture: **SegFormer-B2**\n"
            "- Input resolution: **128 × 800**\n"
            "- Output classes: **4**\n"
            "- Checkpoint validation score: **0.71234** (project validation result, not a live benchmark)\n"
            "- Inference: **four-way flip test-time augmentation**"
        )

    uploaded = st.file_uploader(
        "Upload an industrial surface image",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
    )
    if uploaded is None:
        st.info("Upload an image to begin. The model converts it to grayscale and resizes it to 128 × 800 pixels.")
        return

    try:
        original = Image.open(uploaded).convert("RGB")
    except Exception as exc:
        st.error(f"Could not read this image: {exc}")
        return

    left, right = st.columns(2)
    with left:
        st.image(original, caption="Uploaded image", use_container_width=True)

    run = st.button("Detect defects", type="primary", use_container_width=True)
    if not run:
        st.caption("Click **Detect defects** to run model inference.")
        return

    try:
        model, checkpoint = load_model()
        x, gray = preprocess(original)
        with st.spinner("Running SegFormer-B2 inference…"):
            probs, class_scores = predict(model, x, tta=True)

        params = checkpoint.get("params")
        if not isinstance(params, list) or len(params) != 4:
            raise ValueError("Checkpoint does not contain four class-specific post-processing settings.")

        masks = []
        rows = []
        for i, name in enumerate(CLASS_NAMES):
            p = params[i]
            binary = probs[i] > float(p["thr"])
            pixel_count = int(binary.sum())
            keep = (float(class_scores[i]) >= float(p["gate"])) and (pixel_count >= int(p["min_area"]))
            if not keep:
                binary = np.zeros_like(binary, dtype=bool)
            masks.append(binary)
            rows.append({
                "class": name,
                "confidence": float(class_scores[i]),
                "pixels": int(binary.sum()),
                "detected": bool(binary.any())
            })
        masks = np.stack(masks, axis=0)

        overlay = make_overlay(gray, masks)
        with right:
            st.image(overlay, caption="Prediction overlay (model input resolution)", use_container_width=True)

        st.markdown("### Detection results")
        detected = [row for row in rows if row["detected"]]
        if detected:
            st.success(f"Detected {len(detected)} defect class(es): " + ", ".join(row["class"] for row in detected))
        else:
            st.info("No defect regions passed the model's saved class-specific filters for this image.")

        cols = st.columns(4)
        for i, row in enumerate(rows):
            with cols[i]:
                st.metric(row["class"], "Detected" if row["detected"] else "Not detected")
                st.caption(f"Class score: {row['confidence']:.1%}")
                st.caption(f"Predicted pixels: {row['pixels']:,}")
                if row["detected"]:
                    st.image(masks[i].astype(np.uint8) * 255, caption=f"{row['class']} mask", use_container_width=True)

        st.caption(
            "Note: This is an academic model demonstration. Predictions can contain false positives or "
            "miss defects; they should not be used as the sole basis for industrial quality-control decisions."
        )
    except Exception as exc:
        st.exception(exc)
        st.error("Inference failed. Check the deployment logs and verify that the checkpoint and model dependencies are installed.")

if __name__ == "__main__":
    main()
