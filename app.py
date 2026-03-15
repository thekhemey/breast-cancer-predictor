import streamlit as st
import numpy as np
import pickle
from pathlib import Path

# ── Page setup ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Breast Cancer Predictor",
    page_icon="🎗️",
    layout="centered"
)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    path = Path(__file__).parent / "bc_model.pkl"
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    return bundle["model"], bundle["scaler"], bundle["features"]

model, scaler, FEATURES = load_model()

# ── Feature display names & descriptions ─────────────────────────────────────
FEATURE_INFO = {
    "texture_mean":            ("Texture (Mean)",             0.0,   40.0,  19.0),
    "smoothness_mean":         ("Smoothness (Mean)",          0.05,  0.17,  0.10),
    "compactness_mean":        ("Compactness (Mean)",         0.02,  0.35,  0.10),
    "concave_points_mean":     ("Concave Points (Mean)",      0.0,   0.21,  0.05),
    "symmetry_mean":           ("Symmetry (Mean)",            0.10,  0.31,  0.18),
    "fractal_dimension_mean":  ("Fractal Dimension (Mean)",   0.05,  0.10,  0.06),
    "texture_se":              ("Texture (Std Error)",        0.36,  4.89,  1.22),
    "area_se":                 ("Area (Std Error)",           6.8,   542.0, 40.0),
    "smoothness_se":           ("Smoothness (Std Error)",     0.001, 0.032, 0.007),
    "compactness_se":          ("Compactness (Std Error)",    0.002, 0.136, 0.025),
    "concavity_se":            ("Concavity (Std Error)",      0.0,   0.40,  0.032),
    "concave_points_se":       ("Concave Points (Std Error)", 0.0,   0.053, 0.012),
    "symmetry_se":             ("Symmetry (Std Error)",       0.008, 0.080, 0.021),
    "fractal_dimension_se":    ("Fractal Dimension (Std Error)", 0.0009, 0.030, 0.004),
    "texture_worst":           ("Texture (Worst)",            12.0,  50.0,  25.7),
    "area_worst":              ("Area (Worst)",               185.0, 4254.0,880.0),
    "smoothness_worst":        ("Smoothness (Worst)",         0.07,  0.23,  0.13),
    "compactness_worst":       ("Compactness (Worst)",        0.03,  1.06,  0.25),
    "concavity_worst":         ("Concavity (Worst)",          0.0,   1.26,  0.27),
    "concave_points_worst":    ("Concave Points (Worst)",     0.0,   0.291, 0.11),
    "symmetry_worst":          ("Symmetry (Worst)",           0.16,  0.66,  0.29),
    "fractal_dimension_worst": ("Fractal Dimension (Worst)",  0.055, 0.21,  0.08),
}

SAMPLE_BENIGN = {
    "texture_mean": 14.36, "smoothness_mean": 0.0978, "compactness_mean": 0.0813,
    "concave_points_mean": 0.0478, "symmetry_mean": 0.1885, "fractal_dimension_mean": 0.0577,
    "texture_se": 0.789, "area_se": 23.56, "smoothness_se": 0.00846,
    "compactness_se": 0.0146, "concavity_se": 0.0239, "concave_points_se": 0.0132,
    "symmetry_se": 0.0198, "fractal_dimension_se": 0.0023,
    "texture_worst": 19.26, "area_worst": 711.2, "smoothness_worst": 0.144,
    "compactness_worst": 0.177, "concavity_worst": 0.239, "concave_points_worst": 0.129,
    "symmetry_worst": 0.298, "fractal_dimension_worst": 0.0726,
}

SAMPLE_MALIGNANT = {
    "texture_mean": 10.38, "smoothness_mean": 0.1184, "compactness_mean": 0.2776,
    "concave_points_mean": 0.1471, "symmetry_mean": 0.2419, "fractal_dimension_mean": 0.0787,
    "texture_se": 0.905, "area_se": 153.4, "smoothness_se": 0.0064,
    "compactness_se": 0.049, "concavity_se": 0.0537, "concave_points_se": 0.0159,
    "symmetry_se": 0.03, "fractal_dimension_se": 0.0062,
    "texture_worst": 17.33, "area_worst": 2019.0, "smoothness_worst": 0.162,
    "compactness_worst": 0.666, "concavity_worst": 0.712, "concave_points_worst": 0.265,
    "symmetry_worst": 0.460, "fractal_dimension_worst": 0.119,
}

# ── Session state for sample loading ─────────────────────────────────────────
if "sample" not in st.session_state:
    st.session_state.sample = {}

# ── Title ─────────────────────────────────────────────────────────────────────
st.title("🎗️ Breast Cancer Predictor")
st.markdown("Enter tumour measurements below and click **Predict** to classify the sample as **Benign** or **Malignant**.")
st.markdown("---")

# ── Quick-load buttons ────────────────────────────────────────────────────────
st.markdown("#### 🧪 Load a Sample (Optional)")
st.caption("Not sure what values to enter? Click a button to auto-fill with a real example from the dataset.")

col1, col2, col3 = st.columns([1, 1, 2])
if col1.button("✅  Load Benign Example"):
    st.session_state.sample = SAMPLE_BENIGN.copy()
if col2.button("⚠️  Load Malignant Example"):
    st.session_state.sample = SAMPLE_MALIGNANT.copy()

st.markdown("---")

# ── Input form ────────────────────────────────────────────────────────────────
st.markdown("#### 📋 Tumour Measurements")
st.caption("Use the sliders to set each measurement. Each one describes a property of the cell nuclei from the biopsy image.")

# Group features into 3 sections
groups = {
    "📊 Mean Values  *(average measurement across all nuclei)*": [
        "texture_mean", "smoothness_mean", "compactness_mean",
        "concave_points_mean", "symmetry_mean", "fractal_dimension_mean"
    ],
    "📉 Standard Error  *(how much measurements vary across nuclei)*": [
        "texture_se", "area_se", "smoothness_se", "compactness_se",
        "concavity_se", "concave_points_se", "symmetry_se", "fractal_dimension_se"
    ],
    "📈 Worst Values  *(largest measurement observed across nuclei)*": [
        "texture_worst", "area_worst", "smoothness_worst", "compactness_worst",
        "concavity_worst", "concave_points_worst", "symmetry_worst", "fractal_dimension_worst"
    ],
}

input_values = {}

for group_label, features in groups.items():
    with st.expander(group_label, expanded=True):
        # Two columns for compact layout
        col_a, col_b = st.columns(2)
        for i, feat in enumerate(features):
            label, f_min, f_max, f_mean = FEATURE_INFO[feat]
            default = float(st.session_state.sample.get(feat, f_mean))
            default = max(f_min, min(f_max, default))  # clamp to range
            col = col_a if i % 2 == 0 else col_b
            with col:
                input_values[feat] = st.slider(
                    label,
                    min_value=float(f_min),
                    max_value=float(f_max),
                    value=float(default),
                    key=f"input_{feat}",
                    help=f"Range: {f_min} – {f_max}  |  Typical value: {f_mean}"
                )

st.markdown("---")

# ── Predict button ────────────────────────────────────────────────────────────
predict = st.button("🔍  Predict", type="primary", use_container_width=True)

# ── Result ────────────────────────────────────────────────────────────────────
if predict:
    x = np.array([[input_values[f] for f in FEATURES]])
    x_scaled = scaler.transform(x)
    prediction = model.predict(x_scaled)[0]
    probabilities = model.predict_proba(x_scaled)[0]
    benign_pct    = round(probabilities[0] * 100, 1)
    malignant_pct = round(probabilities[1] * 100, 1)

    st.markdown("---")
    st.markdown("### 🔬 Prediction Result")

    if prediction == 1:
        st.error(f"**⚠️ Malignant** — The model predicts this tumour is **malignant** with **{malignant_pct}%** confidence.")
    else:
        st.success(f"**✅ Benign** — The model predicts this tumour is **benign** with **{benign_pct}%** confidence.")

    # Probability breakdown
    st.markdown("#### Probability Breakdown")
    col_r1, col_r2 = st.columns(2)
    col_r1.metric("Benign Probability",    f"{benign_pct}%")
    col_r2.metric("Malignant Probability", f"{malignant_pct}%")

    # Simple progress bars
    st.markdown("**Benign**")
    st.progress(int(benign_pct))
    st.markdown("**Malignant**")
    st.progress(int(malignant_pct))

    st.markdown("---")
    st.info(
        "⚕️ **Disclaimer:** This tool is for educational purposes only. "
        "It is **not** a substitute for professional medical diagnosis. "
        "Always consult a qualified healthcare professional."
    )

# ── Sidebar info ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ℹ️ About This App")
    st.markdown(
        "This app uses a **Support Vector Machine (SVM)** trained on the "
        "[Wisconsin Breast Cancer Dataset](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic)) "
        "to predict whether a breast tumour is **benign** or **malignant**."
    )

    st.markdown("### 🤖 Model Details")
    st.markdown("""
| Property | Value |
|---|---|
| Algorithm | SVM (RBF kernel) |
| Features | 22 |
| Test Accuracy | **98.25%** |
| Dataset | Wisconsin FNA |
| Samples | 569 |
""")

    st.markdown("### 📖 How To Use")
    st.markdown("""
1. Click **Load Benign** or **Load Malignant** to try a real example, *or* adjust the sliders manually.
2. Click **Predict**.
3. Read the result — green means benign, red means malignant.
""")

    st.markdown("### 🏷️ Label Guide")
    st.markdown("""
- ✅ **Benign** — non-cancerous tumour
- ⚠️ **Malignant** — cancerous tumour
""")

    st.markdown("---")
    st.caption("Built with Streamlit · SVM · scikit-learn")
