import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ======================================
# PAGE CONFIG
# ======================================
st.set_page_config(
    page_title="Wine Feature Reduction (PCA)",
    page_icon="🍷",
    layout="wide"
)

# ======================================
# LOAD CSS
# ======================================
def load_css(file_name):
    try:
        with open(file_name) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        pass

load_css("style.css")

# ======================================
# LOAD DATA & MODELS
# ======================================
# Points directly to the data folder created by train_model.py
df = pd.read_csv("data/wine_data.csv")

X = df.drop("WineType", axis=1)
y = df["WineType"]

pca = joblib.load("models/pca_transform.pkl")
scaler = joblib.load("models/scaler.pkl")

# Pre-transform the entire dataset for background reference plotting
X_scaled_all = scaler.transform(X)
X_pca_all = pca.transform(X_scaled_all)

# ======================================
# HEADER UI
# ======================================
st.markdown("""
<div class="main-header">
<h1>🍷 PCA Dimensionality Reduction Dashboard</h1>
<p>Transforming 13 Chemical Wine Dimensions into 2 Principal Components</p>
</div>
""", unsafe_allow_html=True)

# ======================================
# SIDEBAR MODEL CONTEXT INFO
# ======================================
st.sidebar.title("⚙️ PCA Configuration")
st.sidebar.write("Using Pretrained Principal Component Matrix")
st.sidebar.info(
    f"**PC1 Explains:** {pca.explained_variance_ratio_[0]*100:.2f}%\n\n"
    f"**PC2 Explains:** {pca.explained_variance_ratio_[1]*100:.2f}%\n\n"
    f"**Total Retained Variance (Top 2):** {sum(pca.explained_variance_ratio_[:2])*100:.2f}%"
)

# ======================================
# SIDEBAR DYNAMIC USER INPUT MATRIX
# ======================================
st.sidebar.title("📊 Mix Custom Wine Features")

user_inputs = []
for col in X.columns:
    # Clean up column names for readability (replace underscores with spaces)
    display_name = col.replace("_", " ").title()
    
    value = st.sidebar.slider(
        display_name,
        float(X[col].min()),
        float(X[col].max()),
        float(X[col].mean())
    )
    user_inputs.append(value)

# Flag to execute real-time transformation mapping
input_matrix = np.array([user_inputs])
input_scaled = scaler.transform(input_matrix)
input_pca = pca.transform(input_scaled)[0]

# Render the calculated principal coordinate projections in the sidebar
st.sidebar.markdown(
    f"""
    <div class="prediction-box">
    Calculated 2D Projection Coordinates
    <br><br>
    <strong>PC1:</strong> {input_pca[0]:.3f}<br>
    <strong>PC2:</strong> {input_pca[1]:.3f}
    </div>
    """,
    unsafe_allow_html=True
)

# ======================================
# MAIN DASHBOARD OVERVIEW SECTION
# ======================================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("📊 Dataset Structure Summary")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Original Features Count", X.shape[1])
c2.metric("Total Wine Samples Analyzed", df.shape[0])
c3.metric("Compressed 2D Canvas Target", "2 Components")
c4.metric("Total Information Maintained", f"{sum(pca.explained_variance_ratio_[:2])*100:.1f}%")
st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# DATA PREVIEW
# ======================================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("📋 Raw High-Dimensional Data Preview (13 Original Metrics)")
st.dataframe(df.head(10))
st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# MAIN PCA 2D PROJECTION PLOT WITH LIVE USER TRACKING
# ======================================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("📉 Real-Time 2D Projection Space Map")
st.write("Below is the compressed 2D canvas of the wine data. The **glowing yellow star** dynamically shows where your current sidebar slider selections place your custom wine mix in comparison to the 3 real wine categories.")

fig, ax = plt.subplots(figsize=(10, 6))

# Plot the background reference dataset
scatter = ax.scatter(
    X_pca_all[:, 0], 
    X_pca_all[:, 1], 
    c=y, 
    cmap="brg", 
    alpha=0.5, 
    edgecolors="k", 
    s=50,
    label="Reference Samples"
)

# Overlay the dynamic live user vector point
ax.scatter(
    input_pca[0], 
    input_pca[1], 
    color="yellow", 
    marker="*", 
    s=350, 
    edgecolors="black", 
    linewidths=2, 
    label="Your Custom Wine Mixture"
)

ax.set_xlabel("Principal Component 1 (PC1)")
ax.set_ylabel("Principal Component 2 (PC2)")
ax.set_title("Mapping Custom Features onto Computed PCA Space")
ax.grid(True, alpha=0.3)

# Build a clean comprehensive visual legend layout
legend_handles, _ = scatter.legend_elements()
ax.legend(
    handles=legend_handles + [plt.Line2D([0], [0], marker='*', color='yellow', linestyle='', markersize=15, markeredgecolor='black')],
    labels=['Wine Category 0', 'Wine Category 1', 'Wine Category 2', 'Your Custom Wine Mix'],
    loc="best"
)

st.pyplot(fig)
st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# VARIANCE RATIO PROFILE
# ======================================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("📊 Individual Variance Contribution Breakdown")

fig, ax = plt.subplots(figsize=(10, 3.5))
components_range = range(1, len(pca.explained_variance_ratio_) + 1)
sns.barplot(
    x=list(components_range), 
    y=pca.explained_variance_ratio_ * 100, 
    palette="mako", 
    ax=ax
)
ax.set_xlabel("Principal Component Index")
ax.set_ylabel("Explained Variance %")
ax.set_title("How Much Information Each Individual Component Holds")
st.pyplot(fig)

st.markdown('</div>', unsafe_allow_html=True)