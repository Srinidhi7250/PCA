import os
import pandas as pd
import joblib
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ======================================
# PATH CONFIGURATION (UPDATED)
# ======================================
# Points directly to your active project folder
BASE_DIR = r"C:\Users\dharm\Desktop\PCA"

DATA_DIR = os.path.join(BASE_DIR, "data")
DATA_PATH = os.path.join(DATA_DIR, "wine_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "pca_transform.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")

# Ensure necessary directories exist inside your active folder
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

# ======================================
# LOAD IN-BUILT DATA & SAVE TO CSV
# ======================================
print("Fetching built-in Wine dataset from scikit-learn...")
wine = load_wine()

# Convert to a structured pandas DataFrame
df = pd.DataFrame(data=wine.data, columns=wine.feature_names)
# Storing the target classes (Wine Types: 0, 1, or 2) for visualization reference later
df["WineType"] = wine.target 

print(f"Saving a local copy of the dataset to: {DATA_PATH}")
df.to_csv(DATA_PATH, index=False)

# ======================================
# PREPARE FEATURES FOR PCA
# ======================================
# PCA is unsupervised, so we drop the wine category label column
X = df.drop("WineType", axis=1)

# ======================================
# SCALING (Mandatory for PCA)
# ======================================
print("Normalizing features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ======================================
# PCA MODEL CONFIGURATION
# ======================================
print("Fitting Principal Component Analysis...")
model = PCA(n_components=None, random_state=42)
model.fit(X_scaled)

# ======================================
# SAVE MODEL & SCALER
# ======================================
joblib.dump(model, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print("\n" + "="*40)
print("PCA Pipeline Saved Successfully!")
print(f"-> Saved File Location: {DATA_PATH}")
print(f"-> Total Original Dimensions: {X.shape[1]}")
print(f"-> Top 2 Components Explain: {sum(model.explained_variance_ratio_[:2])*100:.2f}% of total data variance.")
print("="*40)