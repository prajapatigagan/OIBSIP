import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

st.set_page_config(page_title="Spam Detector", page_icon="📧", layout="centered")

try:
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOP_WORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()


def preprocess(text: str) -> str:
    """Same preprocessing as the notebook."""
    text = text.lower()
    text = re.sub(r"(http\S+|www\.\S+)", " url ", text)
    text = re.sub(r"\d+", " num ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [w for w in text.split() if w not in STOP_WORDS]
    return " ".join(STEMMER.stem(w) for w in tokens)


def read_dataset(source, name: str) -> pd.DataFrame:
    if name.lower().endswith(".csv"):
        raw = pd.read_csv(source, encoding="latin-1").iloc[:, :2]
        raw.columns = ["label", "message"]
    else:
        raw = pd.read_csv(source, sep="\t", header=None, names=["label", "message"])
    df = raw.dropna().drop_duplicates().reset_index(drop=True)
    df["label"] = df["label"].str.strip().str.lower()
    return df


@st.cache_resource(show_spinner="Training models...")
def train(df: pd.DataFrame):
    df = df.copy()
    df["clean"] = df["message"].apply(preprocess)
    df["target"] = df["label"].map({"ham": 0, "spam": 1})
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["target"], test_size=0.2, random_state=42, stratify=df["target"]
    )
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    Xtr = tfidf.fit_transform(X_train)
    Xte = tfidf.transform(X_test)

    models = {
        "Linear SVM": LinearSVC(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Multinomial Naive Bayes": MultinomialNB(),
    }
    rows = []
    for name, m in models.items():
        m.fit(Xtr, y_train)
        p = m.predict(Xte)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, p),
            "Precision": precision_score(y_test, p),
            "Recall": recall_score(y_test, p),
            "F1-score": f1_score(y_test, p),
        })
    return tfidf, models, pd.DataFrame(rows)


# ---------------- Load data ----------------
folder = Path(__file__).parent
files = [p for p in folder.glob("*")
         if p.is_file() and p.suffix.lower() in {".tsv", ".csv", ".txt", ""}
         and ("spam" in p.name.lower() or "sms" in p.name.lower())]

if files:
    data = read_dataset(files[0], files[0].name)
else:
    up = st.file_uploader("Upload the spam dataset (SMSSpamCollection.tsv or spam.csv)", type=["tsv", "csv", "txt"])
    if up is None:
        st.info("Dataset not found in this folder. Upload it above to start.")
        st.stop()
    data = read_dataset(up, up.name)

tfidf, models, metrics = train(data)

# ---------------- UI ----------------
st.title("📧 Spam Message Detector")
st.caption("Oasis Infobyte Internship | TF-IDF + Machine Learning")

tab1, tab2 = st.tabs(["Check a message", "Model comparison"])

with tab1:
    model_name = st.selectbox("Choose model", list(models.keys()))

    EXAMPLES = {
        "Spam example": "URGENT! You have won a 1000 cash prize. Call 09061234567 now to claim your reward!",
        "Ham example": "Hey, are we still meeting for lunch tomorrow at 1?",
    }
    c1, c2 = st.columns(2)
    if c1.button("Try a spam example"):
        st.session_state["msg"] = EXAMPLES["Spam example"]
    if c2.button("Try a ham example"):
        st.session_state["msg"] = EXAMPLES["Ham example"]

    message = st.text_area("Type or paste a message", key="msg", height=130)

    if st.button("Check message", type="primary"):
        if not message.strip():
            st.warning("Please enter a message first.")
        else:
            model = models[model_name]
            vec = tfidf.transform([preprocess(message)])
            is_spam = int(model.predict(vec)[0]) == 1

            if is_spam:
                st.error("### 🚨 SPAM")
            else:
                st.success("### ✅ NOT SPAM (Ham)")

            if hasattr(model, "predict_proba"):
                prob = float(model.predict_proba(vec)[0][1])
                st.progress(prob, text=f"Spam probability: {prob * 100:.1f}%")
            else:
                score = float(model.decision_function(vec)[0])
                st.write(f"Decision score: **{score:.2f}** (above 0 means spam, below 0 means ham)")

            with st.expander("See the cleaned text used by the model"):
                st.code(preprocess(message) or "(empty after cleaning)")

with tab2:
    st.subheader("Performance on the test set (spam = positive class)")
    st.dataframe(
        metrics.sort_values("F1-score", ascending=False).style.format(
            {c: "{:.2%}" for c in ["Accuracy", "Precision", "Recall", "F1-score"]}
        ),
        hide_index=True,
    )
    spam_pct = (data["label"] == "spam").mean() * 100
    st.caption(f"Dataset: {len(data)} unique messages, {spam_pct:.1f}% spam. "
               "Recall = share of real spam that was caught; precision = share of flagged messages that were really spam.")
