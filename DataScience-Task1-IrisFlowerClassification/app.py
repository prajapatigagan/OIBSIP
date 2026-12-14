import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(page_title="Iris Flower Classifier", page_icon="🌸", layout="centered")

iris = load_iris()
FEATURES = iris.feature_names
SPECIES = [s.capitalize() for s in iris.target_names]


@st.cache_resource
def train_models():
    """Train all models once (same 80/20 split as the notebook)."""
    X = pd.DataFrame(iris.data, columns=FEATURES)
    y = iris.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    models = {
        "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=200),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }
    accuracies, matrices = {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        accuracies[name] = accuracy_score(y_test, pred)
        matrices[name] = confusion_matrix(y_test, pred)
    return models, accuracies, matrices


models, accuracies, matrices = train_models()

st.title("🌸 Iris Flower Classifier")
st.caption("Oasis Infobyte Internship | Predict the species from flower measurements")

# ---------------- Sidebar inputs ----------------
st.sidebar.header("Flower Measurements (cm)")
model_name = st.sidebar.selectbox("Choose model", list(models.keys()))

df = pd.DataFrame(iris.data, columns=FEATURES)
inputs = []
for f in FEATURES:
    inputs.append(
        st.sidebar.slider(
            f.title(),
            float(df[f].min()),
            float(df[f].max()),
            float(round(df[f].mean(), 1)),
            step=0.1,
        )
    )

# ---------------- Prediction ----------------
sample = pd.DataFrame([inputs], columns=FEATURES)
model = models[model_name]
pred = model.predict(sample)[0]
proba = model.predict_proba(sample)[0]

tab1, tab2 = st.tabs(["Prediction", "Model Comparison"])

with tab1:
    st.subheader("Predicted Species")
    st.success(f"### {SPECIES[pred]}")
    st.write(f"Confidence: **{proba[pred] * 100:.1f}%** using *{model_name}*")

    fig, ax = plt.subplots(figsize=(6, 2.8))
    bars = ax.barh(SPECIES, proba * 100, color=["#8ecae6", "#ffb703", "#8fbc8f"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Probability (%)")
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.invert_yaxis()
    st.pyplot(fig)

    st.write("**Your input:**")
    st.dataframe(sample, hide_index=True)

with tab2:
    st.subheader("Test Accuracy of All Models")
    comp = (
        pd.DataFrame({"Model": list(accuracies), "Accuracy": list(accuracies.values())})
        .sort_values("Accuracy", ascending=False)
        .reset_index(drop=True)
    )
    st.dataframe(comp.style.format({"Accuracy": "{:.2%}"}), hide_index=True)
    st.caption(f"Best on test set: **{comp.loc[0, 'Model']}**")

    st.write(f"**Confusion matrix: {model_name}**")
    fig2, ax2 = plt.subplots(figsize=(4.5, 3.5))
    cm = matrices[model_name]
    ax2.imshow(cm, cmap="Blues")
    ax2.set_xticks(range(3), SPECIES)
    ax2.set_yticks(range(3), SPECIES)
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("Actual")
    for i in range(3):
        for j in range(3):
            ax2.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    st.pyplot(fig2 )