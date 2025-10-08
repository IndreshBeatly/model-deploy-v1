import streamlit as st
import pandas as pd
import numpy as np
import torch
from scipy.signal import decimate
from ppg2bpnet import PPG2BPNetOptimized

# ---------- CONFIG ----------
st.set_page_config(
    page_title="PPG2BP Estimator",
    layout="centered",
    initial_sidebar_state="collapsed"
)
st.markdown(
    """
    <style>
    .main { background-color: #ffffff; color: #000000; }
    </style>
    """, unsafe_allow_html=True
)

# ---------- Helper: classify BP ----------
def classify_bp(sbp, dbp):
    if sbp < 90 or dbp < 60:
        return "Low (Hypotension)", "🔵"
    elif sbp < 120 and dbp < 80:
        return "Normal", "🟢"
    elif 120 <= sbp < 130 and dbp < 80:
        return "Elevated", "🟡"
    elif 130 <= sbp < 140 or 80 <= dbp < 90:
        return "High (Stage 1)", "🟠"
    elif sbp >= 140 or dbp >= 90:
        return "High (Stage 2)", "🔴"
    else:
        return "Unclassified", "⚪"

# ---------- Helper: process CSV ----------
def process_csv(file):
    df = pd.read_csv(file)
    if "x0001" not in df.columns:
        st.error("Column 'x0001' not found.")
        return None
    ppg = df["x0001"].astype(np.float32).to_numpy()
    ppg = np.nan_to_num(ppg, nan=0.0, posinf=0.0, neginf=0.0)
    if len(ppg) < 30000:
        st.error("File must have at least 30000 samples (60s @ 500Hz).")
        return None
    segment = ppg[10000:15000]  # 20–30 s
    down = decimate(segment, q=10, ftype='fir', zero_phase=True).astype(np.float32)
    return down

# ---------- UI ----------
st.title(" PPG2BP Application")
st.write("Upload **two CSV files** (Calibration + Target) each with column `x0001` sampled at **500 Hz for 60 s**.")

col1, col2 = st.columns(2)
with col1:
    calib_csv = st.file_uploader("Calibration CSV", type=["csv"])
    sbp_input = st.number_input("Calibration SBP (mmHg)", min_value=50.0, max_value=200.0, value=120.0)
with col2:
    target_csv = st.file_uploader("Target CSV", type=["csv"])
    dbp_input = st.number_input("Calibration DBP (mmHg)", min_value=30.0, max_value=150.0, value=80.0)

if st.button("Calculate Prediction"):
    if not calib_csv or not target_csv:
        st.warning("Please upload both files.")
    else:
        ppg_calib = process_csv(calib_csv)
        ppg_target = process_csv(target_csv)
        if ppg_calib is None or ppg_target is None:
            st.stop()

        # Prepare tensors
        device = torch.device("cpu")
        ppg_c = torch.from_numpy(ppg_calib).unsqueeze(0).unsqueeze(0).to(device)
        ppg_t = torch.from_numpy(ppg_target).unsqueeze(0).unsqueeze(0).to(device)
        sbp_c = torch.tensor([[sbp_input]], dtype=torch.float32).to(device)
        dbp_c = torch.tensor([[dbp_input]], dtype=torch.float32).to(device)

        # Load model
        model = PPG2BPNetOptimized().to(device)
        state = torch.load("./best_ppg2bp_net.pth", map_location=device)
        model.load_state_dict(state)
        model.eval()

        # Predict
        with torch.no_grad():
            out = model(ppg_t, ppg_c, sbp_c, dbp_c)
            sbp_pred, dbp_pred = out[0].tolist()

        category, icon = classify_bp(sbp_pred, dbp_pred)

        st.subheader("Predicted Blood Pressure")
        st.metric("SBP (mmHg)", f"{sbp_pred:.2f}")
        st.metric("DBP (mmHg)", f"{dbp_pred:.2f}")
        st.success(f"{icon} Category: **{category}**")
