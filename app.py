import os
import tempfile

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch
from sklearn.preprocessing import MinMaxScaler

from model import AttentionUNet3D_BN

st.set_page_config(page_title="Brain Tumor Segmentation", layout="wide")
st.title("Brain Tumor Segmentation")
st.markdown("Upload **FLAIR**, **T1ce**, and **T2** MRI scans to segment brain tumor regions.")

REGION_COLORS  = {1: "red", 2: "green", 3: "blue"}
REGION_NAMES   = {1: "Necrotic Core", 2: "Edema", 3: "Enhancing Tumor"}
OVERLAY_COLORS = {1: [1, 0, 0], 2: [0, 1, 0], 3: [0, 0, 1]}


@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AttentionUNet3D_BN(in_channels=3, num_classes=4).to(device)
    model.load_state_dict(
        torch.load("run4_bn_lr3e4_best.pth", map_location=device)
    )
    model.eval()
    return model, device


def load_nifti(uploaded_file, return_voxel_size=False):
    suffix = ".nii.gz" if uploaded_file.name.endswith(".gz") else ".nii"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(uploaded_file.read())
        tmp_path = f.name
    img  = nib.load(tmp_path)
    data = img.get_fdata()
    voxel_size = img.header.get_zooms()[:3]            # (x, y, z) in mm
    os.unlink(tmp_path)
    if return_voxel_size:
        return data, voxel_size
    return data


def preprocess(flair, t1ce, t2):
    scaler = MinMaxScaler()

    def normalize(vol):
        return scaler.fit_transform(
            vol.reshape(-1, vol.shape[-1])
        ).reshape(vol.shape)

    flair = normalize(flair)
    t1ce  = normalize(t1ce)
    t2    = normalize(t2)

    combined = np.stack([flair, t1ce, t2], axis=3)   # (H, W, D, 3)
    combined = combined[56:184, 56:184, 13:141]       # (128, 128, 128, 3)
    return combined


def preprocess_seg(seg_raw):
    seg = seg_raw.astype(np.uint8)
    seg[seg == 4] = 3                                 # remap label 4 → 3
    seg = seg[56:184, 56:184, 13:141]                 # same crop as images
    return seg


def run_inference(combined, model, device):
    inp = np.transpose(combined, (3, 0, 1, 2))        # (3, 128, 128, 128)
    inp = torch.from_numpy(inp.astype(np.float32)).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(inp), dim=1)[0].cpu().numpy()  # (4, 128, 128, 128)
        pred  = np.argmax(probs, axis=0)                           # (128, 128, 128)
    return pred, probs


def region_confidence(pred, probs):
    scores = {}
    for cls, name in REGION_NAMES.items():
        mask = pred == cls
        if mask.sum() > 0:
            scores[name] = float(probs[cls][mask].mean())
        else:
            scores[name] = 0.0
    return scores


def dice_score(pred, gt, cls, smooth=1e-6):
    p = (pred == cls).astype(np.float32).reshape(-1)
    t = (gt   == cls).astype(np.float32).reshape(-1)
    return (2 * (p * t).sum() + smooth) / (p.sum() + t.sum() + smooth)


def dice_region(pred, gt, labels, smooth=1e-6):
    p = np.isin(pred, labels).astype(np.float32).reshape(-1)
    t = np.isin(gt,   labels).astype(np.float32).reshape(-1)
    return (2 * (p * t).sum() + smooth) / (p.sum() + t.sum() + smooth)


def voxel_to_cm3(voxel_count, voxel_size_mm):
    mm3 = voxel_count * float(voxel_size_mm[0]) * float(voxel_size_mm[1]) * float(voxel_size_mm[2])
    return mm3 / 1000.0


def mask_to_rgb(mask):
    rgb = np.zeros((*mask.shape, 3), dtype=np.float32)
    for label, color in OVERLAY_COLORS.items():
        for ch in range(3):
            rgb[:, :, :, ch] += (mask == label).astype(np.float32) * color[ch]
    return rgb


def best_tumor_slice(pred):
    counts = [np.sum(pred[:, :, s] > 0) for s in range(pred.shape[2])]
    return int(np.argmax(counts))


def plot_slice(img_2d, title, cmap="gray"):
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(img_2d, cmap=cmap)
    ax.set_title(title, fontsize=11)
    ax.axis("off")
    plt.tight_layout()
    return fig


def build_3d_figure(pred, t1ce_vol):
    fig = go.Figure()

    # Brain surface — semi-transparent isosurface from T1ce volume
    x, y, z = np.mgrid[0:t1ce_vol.shape[0], 0:t1ce_vol.shape[1], 0:t1ce_vol.shape[2]]
    fig.add_trace(go.Isosurface(
        x=x.flatten(), y=y.flatten(), z=z.flatten(),
        value=t1ce_vol.flatten(),
        isomin=0.15,
        isomax=0.20,
        surface_count=1,
        colorscale=[[0, "lightgrey"], [1, "lightgrey"]],
        showscale=False,
        opacity=0.08,
        name="Brain Surface",
        caps=dict(x_show=False, y_show=False, z_show=False),
    ))

   
    for cls in [1, 2, 3]:
        coords = np.argwhere(pred == cls)
        if len(coords) == 0:
            continue
        step = max(1, len(coords) // 3000)
        coords = coords[::step]
        fig.add_trace(go.Scatter3d(
            x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
            mode="markers",
            marker=dict(size=2, color=REGION_COLORS[cls], opacity=0.6),
            name=REGION_NAMES[cls],
        ))

    fig.update_layout(
        scene=dict(
            xaxis_title="X", yaxis_title="Y", zaxis_title="Z",
            bgcolor="black",
            xaxis=dict(showbackground=False),
            yaxis=dict(showbackground=False),
            zaxis=dict(showbackground=False),
        ),
        paper_bgcolor="black",
        font_color="white",
        legend=dict(font=dict(color="white")),
        margin=dict(l=0, r=0, b=0, t=0),
    )
    return fig


st.sidebar.header("Upload MRI Scans")
flair_file = st.sidebar.file_uploader("FLAIR (.nii / .nii.gz)", type=["nii", "gz"])
t1ce_file  = st.sidebar.file_uploader("T1ce  (.nii / .nii.gz)", type=["nii", "gz"])
t2_file    = st.sidebar.file_uploader("T2    (.nii / .nii.gz)", type=["nii", "gz"])

st.sidebar.markdown("---")
st.sidebar.header("Validation (Optional)")
seg_file = st.sidebar.file_uploader("Ground Truth Seg (.nii / .nii.gz)", type=["nii", "gz"])

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Tumor regions**\n"
    "- 🔴 Necrotic Core\n"
    "- 🟢 Edema\n"
    "- 🔵 Enhancing Tumor"
)

if flair_file and t1ce_file and t2_file:
    model, device = load_model()

    with st.spinner("Loading and preprocessing scans..."):
        t1ce_raw, voxel_size = load_nifti(t1ce_file, return_voxel_size=True)
        flair    = load_nifti(flair_file)
        t2       = load_nifti(t2_file)
        combined = preprocess(flair, t1ce_raw, t2)

    with st.spinner("Running inference — this may take 1–2 minutes on CPU..."):
        pred, probs = run_inference(combined, model, device)


    gt = None
    if seg_file:
        gt = preprocess_seg(load_nifti(seg_file))

    sl = best_tumor_slice(pred if gt is None else gt)


    st.subheader("Input MRI Scans")
    c1, c2, c3 = st.columns(3)
    c1.pyplot(plot_slice(combined[:, :, sl, 0], "FLAIR"))
    c2.pyplot(plot_slice(combined[:, :, sl, 1], "T1ce"))
    c3.pyplot(plot_slice(combined[:, :, sl, 2], "T2"))


    st.subheader("Predicted Segmentation")
    pred_rgb = mask_to_rgb(pred)
    t1ce_rgb = np.stack([combined[:, :, sl, 1]] * 3, axis=-1)
    pred_overlay = np.clip(t1ce_rgb * 0.7 + pred_rgb[:, :, sl] * 0.3, 0, 1)

    if gt is not None:
        gt_rgb = mask_to_rgb(gt)
        gt_overlay = np.clip(t1ce_rgb * 0.7 + gt_rgb[:, :, sl] * 0.3, 0, 1)
        c1, c2, c3 = st.columns(3)
        c1.pyplot(plot_slice(combined[:, :, sl, 1], "T1ce Input"))
        c2.pyplot(plot_slice(gt_overlay,   "Ground Truth",       cmap=None))
        c3.pyplot(plot_slice(pred_overlay, "Prediction Overlay", cmap=None))
    else:
        c1, c2 = st.columns(2)
        c1.pyplot(plot_slice(combined[:, :, sl, 1], "T1ce Input"))
        c2.pyplot(plot_slice(pred_overlay, "Prediction Overlay", cmap=None))


    if gt is not None:
        st.subheader("Validation — Dice Scores")

        # Per-class Dice
        ncr = dice_score(pred, gt, 1)
        ed  = dice_score(pred, gt, 2)
        et  = dice_score(pred, gt, 3)
        avg = (ncr + ed + et) / 3

        st.markdown("**Per-Class Dice**")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Necrotic Core",   f"{ncr:.4f}")
        c2.metric("Edema",           f"{ed:.4f}")
        c3.metric("Enhancing Tumor", f"{et:.4f}")
        c4.metric("Avg Tumor Dice",  f"{avg:.4f}")


        wt = dice_region(pred, gt, [1, 2, 3])   
        tc = dice_region(pred, gt, [1, 3])       
        et_brats = dice_score(pred, gt, 3)       

        st.markdown("**BraTS Standard Regions**")
        c1, c2, c3 = st.columns(3)
        c1.metric("Whole Tumor (WT)",  f"{wt:.4f}")
        c2.metric("Tumor Core (TC)",   f"{tc:.4f}")
        c3.metric("Enhancing Tumor (ET)", f"{et_brats:.4f}")


    st.subheader("Model Confidence per Region")
    conf_scores = region_confidence(pred, probs)
    c1, c2, c3 = st.columns(3)
    c1.metric("Necrotic Core",   f"{conf_scores['Necrotic Core']:.2%}")
    c2.metric("Edema",           f"{conf_scores['Edema']:.2%}")
    c3.metric("Enhancing Tumor", f"{conf_scores['Enhancing Tumor']:.2%}")


    st.subheader("3D Tumor View")
    st.plotly_chart(build_3d_figure(pred, combined[:, :, :, 1]), use_container_width=True)

    st.subheader("Tumor Region Summary")

    ncr_v = int(np.sum(pred == 1))
    ed_v  = int(np.sum(pred == 2))
    et_v  = int(np.sum(pred == 3))

    st.markdown("**Voxel Count**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Necrotic Core",   f"{ncr_v:,} voxels")
    c2.metric("Edema",           f"{ed_v:,} voxels")
    c3.metric("Enhancing Tumor", f"{et_v:,} voxels")

    st.markdown("**Physical Volume (cm³)**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Necrotic Core",   f"{voxel_to_cm3(ncr_v, voxel_size):.2f} cm³")
    c2.metric("Edema",           f"{voxel_to_cm3(ed_v,  voxel_size):.2f} cm³")
    c3.metric("Enhancing Tumor", f"{voxel_to_cm3(et_v,  voxel_size):.2f} cm³")

else:
    st.info("Upload FLAIR, T1ce, and T2 files in the sidebar to begin.")
