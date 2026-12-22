"""
OIBSIP Demo App - one dashboard for all three internship tasks.

Place this file in the repo root (next to the task folders) and run:
    streamlit run demo_app.py

It finds each task folder by name (a folder containing 'Iris', 'Unemployment' or 'Spam').
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="OIBSIP Demo", page_icon="🚀", layout="wide")
sns.set_theme(style="whitegrid")

ROOT = Path(__file__).resolve().parent


# =====================================================================
# Helpers
# =====================================================================
def find_dir(keyword):
    for p in sorted(ROOT.iterdir()):
        if p.is_dir() and keyword.lower() in p.name.lower() and not p.name.startswith("."):
            return p
    return None


def find_file(folder, keywords, exts):
    if folder is None:
        return None
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in exts and any(k in p.name.lower() for k in keywords):
            return p
    return None


# =====================================================================
# PAGE: Home
# =====================================================================
def page_home():
    st.title("🚀 OIBSIP Internship Demo")
    st.caption("Oasis Infobyte Student Internship Program | Data Science projects in one place")
    st.write("Use the **sidebar** to open each project. Every page is a working demo of the matching notebook.")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("🌸 Iris Flower Classification")
        st.write("Predict the iris species from flower measurements.")
        st.metric("Best model (test accuracy)", "KNN - 100%")
        st.caption("Models: KNN, Logistic Regression, Decision Tree, Random Forest")
    with c2:
        st.subheader("📉 Unemployment Analysis")
        st.write("State-wise unemployment in India and the COVID-19 impact.")
        st.metric("Average unemployment", "9.51% → 17.77%", "+8.26 pts after lockdown", delta_color="inverse")
        st.caption("May 2019 to June 2020, 28 states, rural and urban")
    with c3:
        st.subheader("📧 Spam Detection")
        st.write("Classify messages as spam or ham using TF-IDF and ML.")
        st.metric("Best model F1-score", "Linear SVM - 94.07%", "Recall 90.84%")
        st.caption("Models: Naive Bayes, Logistic Regression, Linear SVM")

    st.divider()
    st.write("**Project folders found:**")
    for label, key in [("Iris", "iris"), ("Unemployment", "unemployment"), ("Spam", "spam")]:
        d = find_dir(key)
        if label == "Iris":
            st.write(f"- {label}: dataset is built into scikit-learn" + (f" (folder `{d.name}`)" if d else ""))
        else:
            st.write(f"- {label}: " + (f"`{d.name}` ✅" if d else "folder not found (you can upload the dataset on that page)"))


# =====================================================================
# PAGE: Task 1 - Iris
# =====================================================================
@st.cache_resource
def iris_models():
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = iris.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    models = {
        "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=200),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }
    acc, cms = {}, {}
    for n, m in models.items():
        m.fit(Xtr, ytr)
        p = m.predict(Xte)
        acc[n] = accuracy_score(yte, p)
        cms[n] = confusion_matrix(yte, p)
    return iris, X, y, models, acc, cms


def page_iris():
    iris, X, y, models, acc, cms = iris_models()
    species = [s.capitalize() for s in iris.target_names]
    feats = iris.feature_names

    st.title("🌸 Iris Flower Classification")
    st.caption("Task: predict the species from sepal and petal measurements")

    st.sidebar.markdown("---")
    st.sidebar.subheader("Flower measurements (cm)")
    model_name = st.sidebar.selectbox("Model", list(models.keys()))
    vals = [st.sidebar.slider(f.title(), float(X[f].min()), float(X[f].max()),
                              float(round(X[f].mean(), 1)), step=0.1) for f in feats]

    sample = pd.DataFrame([vals], columns=feats)
    model = models[model_name]
    pred = int(model.predict(sample)[0])
    proba = model.predict_proba(sample)[0]

    t1, t2 = st.tabs(["Prediction", "Model comparison"])
    with t1:
        c1, c2 = st.columns(2)
        with c1:
            st.success(f"## {species[pred]}")
            st.write(f"Confidence: **{proba[pred] * 100:.1f}%** using *{model_name}*")
            fig, ax = plt.subplots(figsize=(5, 2.6))
            bars = ax.barh(species, proba * 100, color=["#8ecae6", "#ffb703", "#8fbc8f"])
            ax.set_xlim(0, 100)
            ax.set_xlabel("Probability (%)")
            ax.bar_label(bars, fmt="%.1f%%", padding=3)
            ax.invert_yaxis()
            st.pyplot(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(5, 4))
            for i, sp in enumerate(species):
                m = y == i
                ax.scatter(X.loc[m, feats[2]], X.loc[m, feats[3]], label=sp, alpha=0.7)
            ax.scatter(vals[2], vals[3], marker="*", s=350, color="black", label="Your flower")
            ax.set_xlabel("Petal length (cm)")
            ax.set_ylabel("Petal width (cm)")
            ax.set_title("Where your flower sits in the data")
            ax.legend()
            st.pyplot(fig)
    with t2:
        comp = pd.DataFrame({"Model": list(acc), "Test accuracy": list(acc.values())}) \
            .sort_values("Test accuracy", ascending=False).reset_index(drop=True)
        st.dataframe(comp.style.format({"Test accuracy": "{:.2%}"}), hide_index=True, width="stretch")
        cm = cms[model_name]
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(3), species)
        ax.set_yticks(range(3), species)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        st.write(f"**Confusion matrix: {model_name}**")
        st.pyplot(fig)


# =====================================================================
# PAGE: Task 2 - Unemployment
# =====================================================================
UN_NUM = ["Unemployment_Rate", "Employed", "Labour_Participation_Rate"]
LOCKDOWN = pd.Timestamp("2020-03-25")


def clean_unemployment(raw):
    df = raw.copy()
    df.columns = df.columns.str.strip()
    df = df.dropna(how="all").drop_duplicates().reset_index(drop=True)
    rename = {}
    for c in df.columns:
        low = c.lower()
        if "unemployment rate" in low:
            rename[c] = "Unemployment_Rate"
        elif "employed" in low:
            rename[c] = "Employed"
        elif "participation" in low:
            rename[c] = "Labour_Participation_Rate"
    df = df.rename(columns=rename)
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip()
    try:
        df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
    except ValueError:
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    for col in UN_NUM:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


@st.cache_data
def load_unemployment(source):
    return clean_unemployment(pd.read_csv(source))


def page_unemployment():
    st.title("📉 Unemployment Analysis in India")
    st.caption("Task: regional trends and the impact of the COVID-19 lockdown")

    f = find_file(find_dir("unemployment"), ["unemploy"], {".csv"})
    if f:
        df = load_unemployment(f)
    else:
        up = st.file_uploader("Upload 'Unemployment in India.csv'", type="csv")
        if up is None:
            st.info("Dataset not found. Upload it above.")
            return
        df = load_unemployment(up)

    regions = sorted(df["Region"].unique())
    st.sidebar.markdown("---")
    st.sidebar.subheader("Filters")
    default = [s for s in ["Delhi", "Maharashtra", "Tamil Nadu", "Uttar Pradesh", "Kerala"] if s in regions] or regions[:3]
    selected = st.sidebar.multiselect("States for trend chart", regions, default=default)

    avg_state = df.groupby("Region")["Unemployment_Rate"].mean().sort_values(ascending=False)
    monthly = df.groupby(df["Date"].dt.to_period("M"))["Unemployment_Rate"].mean()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("States", df["Region"].nunique())
    k2.metric("Average unemployment", f"{df['Unemployment_Rate'].mean():.2f}%")
    k3.metric("Highest state (avg)", avg_state.index[0], f"{avg_state.iloc[0]:.1f}%", delta_color="off")
    k4.metric("Peak month", monthly.idxmax().strftime("%b %Y"), f"{monthly.max():.1f}%", delta_color="off")

    t1, t2, t3, t4 = st.tabs(["Trend", "Top 10 states", "Correlation", "Pre vs Post COVID"])
    with t1:
        state_month = df.groupby(["Region", "Date"])["Unemployment_Rate"].mean().reset_index()
        fig, ax = plt.subplots(figsize=(11, 4.8))
        avg = df.groupby("Date")["Unemployment_Rate"].mean()
        ax.plot(avg.index, avg.values, color="black", linewidth=2.5, linestyle=":", label="All-state average")
        for s in selected:
            sub = state_month[state_month["Region"] == s].sort_values("Date")
            ax.plot(sub["Date"], sub["Unemployment_Rate"], marker="o", label=s)
        ax.axvline(LOCKDOWN, color="red", linestyle="--", label="Lockdown (25 Mar 2020)")
        ax.set_ylabel("Unemployment rate (%)")
        ax.legend(ncol=2)
        plt.xticks(rotation=45)
        st.pyplot(fig)
    with t2:
        top10 = avg_state.head(10).sort_values()
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(top10.index, top10.values, color=sns.color_palette("rocket_r", len(top10)))
        for i, v in enumerate(top10.values):
            ax.text(v + 0.2, i, f"{v:.1f}%", va="center")
        ax.set_xlabel("Average unemployment rate (%)")
        st.pyplot(fig)
    with t3:
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        sns.heatmap(df[UN_NUM].corr(), annot=True, cmap="coolwarm", vmin=-1, vmax=1, fmt=".2f", ax=ax)
        st.pyplot(fig)
    with t4:
        period = np.where(df["Date"] < LOCKDOWN, "Pre-COVID", "Post-COVID")
        full = df.assign(Period=period)
        avg_p = full.groupby("Period")[UN_NUM].mean().loc[["Pre-COVID", "Post-COVID"]]
        pre, post = avg_p.loc["Pre-COVID", "Unemployment_Rate"], avg_p.loc["Post-COVID", "Unemployment_Rate"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Pre-COVID average", f"{pre:.2f}%")
        m2.metric("Post-COVID average", f"{post:.2f}%")
        m3.metric("Change", f"{post - pre:+.2f} pts", delta_color="off")
        sp = full.pivot_table(index="Region", columns="Period", values="Unemployment_Rate", aggfunc="mean")
        sp["Change"] = (sp["Post-COVID"] - sp["Pre-COVID"]).round(2)
        st.write("**States with the biggest increase (percentage points):**")
        st.dataframe(sp.round(2).sort_values("Change", ascending=False).head(10), width="stretch")


# =====================================================================
# PAGE: Task 4 - Spam detection
# =====================================================================
@st.cache_resource
def nlp_tools():
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
    try:
        sw = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        sw = set(stopwords.words("english"))
    return sw, PorterStemmer()


def preprocess(text):
    sw, stemmer = nlp_tools()
    text = str(text).lower()
    text = re.sub(r"(http\S+|www\.\S+)", " url ", text)
    text = re.sub(r"\d+", " num ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(stemmer.stem(w) for w in text.split() if w not in sw)


def read_spam(source, name):
    if name.lower().endswith(".csv"):
        raw = pd.read_csv(source, encoding="latin-1").iloc[:, :2]
        raw.columns = ["label", "message"]
    else:
        raw = pd.read_csv(source, sep="\t", header=None, names=["label", "message"])
    df = raw.dropna().drop_duplicates().reset_index(drop=True)
    df["label"] = df["label"].str.strip().str.lower()
    return df


@st.cache_resource(show_spinner="Training spam models (first time only)...")
def train_spam(df):
    df = df.copy()
    df["clean"] = df["message"].apply(preprocess)
    df["target"] = df["label"].map({"ham": 0, "spam": 1})
    Xtr, Xte, ytr, yte = train_test_split(df["clean"], df["target"], test_size=0.2,
                                          random_state=42, stratify=df["target"])
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    A, B = tfidf.fit_transform(Xtr), tfidf.transform(Xte)
    models = {"Linear SVM": LinearSVC(), "Logistic Regression": LogisticRegression(max_iter=1000),
              "Multinomial Naive Bayes": MultinomialNB()}
    rows = []
    for n, m in models.items():
        m.fit(A, ytr)
        p = m.predict(B)
        rows.append({"Model": n, "Accuracy": accuracy_score(yte, p), "Precision": precision_score(yte, p),
                     "Recall": recall_score(yte, p), "F1-score": f1_score(yte, p)})
    return tfidf, models, pd.DataFrame(rows)


def spam_score(model, vec):
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(vec)[0][1])
    return float(1 / (1 + np.exp(-model.decision_function(vec)[0] * 2)))


def page_spam():
    st.title("📧 Spam Message Detector")
    st.caption("Task: classify messages as spam or ham with TF-IDF and machine learning")

    f = find_file(find_dir("spam"), ["spam", "sms"], {".tsv", ".csv", ".txt", ""})
    if f:
        data = read_spam(f, f.name)
    else:
        up = st.file_uploader("Upload SMSSpamCollection.tsv or spam.csv", type=["tsv", "csv", "txt"])
        if up is None:
            st.info("Dataset not found. Upload it above.")
            return
        data = read_spam(up, up.name)

    tfidf, models, metrics = train_spam(data)
    st.sidebar.markdown("---")
    model_name = st.sidebar.selectbox("Model", list(models.keys()))
    model = models[model_name]

    t1, t2 = st.tabs(["Check a message", "Model comparison"])
    with t1:
        examples = {
            "🚨 Prize scam": "URGENT! You have won a 1000 cash prize. Call 09061234567 now to claim your reward!",
            "🚨 Free offer": "Free entry in a weekly competition! Text WIN to 80086 now to receive your free ringtone.",
            "✅ Normal chat": "Hey, are we still meeting for lunch tomorrow at 1?",
            "✅ Class notes": "Can you send me the notes from today's class? I missed the last lecture.",
        }
        cols = st.columns(len(examples))
        for col, (label, text) in zip(cols, examples.items()):
            if col.button(label, width="stretch"):
                st.session_state["spam_msg"] = text
        message = st.text_area("Type or paste a message", key="spam_msg", height=120)
        if st.button("Check message", type="primary"):
            if not message.strip():
                st.warning("Please enter a message first.")
            else:
                vec = tfidf.transform([preprocess(message)])
                is_spam = int(model.predict(vec)[0]) == 1
                score = spam_score(model, vec)
                if is_spam:
                    st.error("## 🚨 SPAM")
                else:
                    st.success("## ✅ NOT SPAM")
                label = "Spam probability" if hasattr(model, "predict_proba") else "Spam score (approximate)"
                st.progress(min(max(score, 0.0), 1.0), text=f"{label}: {score * 100:.1f}%")
    with t2:
        ordered = metrics.sort_values("F1-score", ascending=False).reset_index(drop=True)
        st.dataframe(ordered.style.format({c: "{:.2%}" for c in ["Accuracy", "Precision", "Recall", "F1-score"]}),
                     hide_index=True, width="stretch")
        st.caption(f"{len(data):,} unique messages, {(data['label'] == 'spam').mean() * 100:.1f}% spam. "
                   "Recall = share of real spam caught; precision = share of flagged messages that were really spam.")


# =====================================================================
# Navigation
# =====================================================================
PAGES = {
    "🏠 Home": page_home,
    "🌸 Iris Flower Classification": page_iris,
    "📉 Unemployment Analysis": page_unemployment,
    "📧 Spam Detection": page_spam,
}

st.sidebar.title("🚀 OIBSIP Projects")
choice = st.sidebar.radio("Go to", list(PAGES.keys()), label_visibility="collapsed")
PAGES[choice]()
