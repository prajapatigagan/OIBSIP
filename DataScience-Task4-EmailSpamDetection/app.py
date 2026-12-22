import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

st.set_page_config(page_title="Spam Detector", page_icon="📧", layout="wide")

# ---------------------------------------------------------------- NLP setup
try:
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOP_WORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()


def preprocess(text: str) -> str:
    """Same preprocessing as the notebook."""
    text = str(text).lower()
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


@st.cache_resource(show_spinner="Training models (only the first time)...")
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
    rows, cms = [], {}
    for name, m in models.items():
        m.fit(Xtr, y_train)
        p = m.predict(Xte)
        cms[name] = confusion_matrix(y_test, p)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, p),
            "Precision": precision_score(y_test, p),
            "Recall": recall_score(y_test, p),
            "F1-score": f1_score(y_test, p),
        })
    return tfidf, models, pd.DataFrame(rows), cms


def spam_score(model, vec) -> float:
    """Return a 0-1 spam score (probability if available, otherwise a squashed decision score)."""
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(vec)[0][1])
    return float(1 / (1 + np.exp(-model.decision_function(vec)[0] * 2)))


def word_contributions(model, tfidf, vec):
    """Which words pushed the message towards spam (positive) or ham (negative)."""
    if hasattr(model, "coef_"):
        w = np.asarray(model.coef_[0]).ravel()
    else:  # Naive Bayes
        w = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    names = tfidf.get_feature_names_out()
    row = vec.tocoo()
    items = [(names[j], float(v * w[j])) for j, v in zip(row.col, row.data)]
    return sorted(items, key=lambda x: x[1])


# ---------------------------------------------------------------- Load data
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

tfidf, models, metrics, cms = train(data)

# ---------------------------------------------------------------- Sidebar
st.sidebar.title("⚙️ Settings")
model_name = st.sidebar.selectbox("Model", list(models.keys()),
                                  help="Linear SVM had the best F1-score in our tests.")
row = metrics[metrics["Model"] == model_name].iloc[0]
st.sidebar.markdown("**Test-set performance**")
st.sidebar.metric("Accuracy", f"{row['Accuracy']:.2%}")
st.sidebar.metric("Recall (spam caught)", f"{row['Recall']:.2%}")
st.sidebar.metric("Precision", f"{row['Precision']:.2%}")
st.sidebar.caption(f"Trained on {len(data):,} unique messages "
                   f"({(data['label'] == 'spam').mean() * 100:.1f}% spam).")
model = models[model_name]

# ---------------------------------------------------------------- Header
st.title("📧 Spam Message Detector")
st.caption("Oasis Infobyte Internship | NLP + TF-IDF + Machine Learning")

tab1, tab2, tab3, tab4 = st.tabs(["🔍 Check a message", "📑 Batch check", "📊 Model comparison", "🗂️ Dataset"])

# ---------------------------------------------------------------- Tab 1
with tab1:
    EXAMPLES = {
        "🚨 Prize scam": "URGENT! You have won a 1000 cash prize. Call 09061234567 now to claim your reward!",
        "🚨 Free offer": "Free entry in a weekly competition! Text WIN to 80086 now to receive your free ringtone.",
        "✅ Normal chat": "Hey, are we still meeting for lunch tomorrow at 1?",
        "✅ Class notes": "Can you send me the notes from today's class? I missed the last lecture.",
    }
    st.write("**Try an example:**")
    cols = st.columns(len(EXAMPLES))
    for col, (label, text) in zip(cols, EXAMPLES.items()):
        if col.button(label, width="stretch"):
            st.session_state["msg"] = text

    message = st.text_area("Type or paste a message", key="msg", height=130,
                           placeholder="e.g. Congratulations! You have won a free iPhone...")

    if st.button("Check message", type="primary"):
        if not message.strip():
            st.warning("Please enter a message first.")
        else:
            cleaned = preprocess(message)
            vec = tfidf.transform([cleaned])
            is_spam = int(model.predict(vec)[0]) == 1
            score = spam_score(model, vec)

            left, right = st.columns([1, 1])
            with left:
                if is_spam:
                    st.error("## 🚨 SPAM")
                    st.write("This message looks like spam. Do not click links or share personal details.")
                else:
                    st.success("## ✅ NOT SPAM")
                    st.write("This message looks like a normal (ham) message.")
                label = "Spam probability" if hasattr(model, "predict_proba") else "Spam score"
                st.progress(min(max(score, 0.0), 1.0), text=f"{label}: {score * 100:.1f}%")
                if not hasattr(model, "predict_proba"):
                    st.caption("Linear SVM does not give true probabilities, so this is an approximate score.")

            with right:
                contrib = word_contributions(model, tfidf, vec)
                if contrib:
                    st.write("**Why this result? (words that influenced the model)**")
                    top = contrib[:5] + contrib[-5:]
                    seen, uniq = set(), []
                    for w, v in top:
                        if w not in seen:
                            seen.add(w)
                            uniq.append((w, v))
                    uniq.sort(key=lambda x: x[1])
                    fig, ax = plt.subplots(figsize=(5, 3.2))
                    ax.barh([w for w, _ in uniq], [v for _, v in uniq],
                            color=["#e8504c" if v > 0 else "#4c9be8" for _, v in uniq])
                    ax.axvline(0, color="grey", linewidth=0.8)
                    ax.set_xlabel("← towards ham        towards spam →")
                    plt.tight_layout()
                    st.pyplot(fig)
                else:
                    st.info("No known words found in this message, so the model has little to go on.")

            with st.expander("See the cleaned text used by the model"):
                st.code(cleaned or "(empty after cleaning)")

# ---------------------------------------------------------------- Tab 2
with tab2:
    st.subheader("Check many messages at once")
    st.write("Paste messages (one per line) or upload a `.txt` / `.csv` file (first column or a `message` column).")
    bulk = st.text_area("Messages (one per line)", height=140, key="bulk")
    upl = st.file_uploader("...or upload a file", type=["txt", "csv"], key="bulk_file")

    msgs = [m.strip() for m in bulk.splitlines() if m.strip()]
    if upl is not None:
        if upl.name.lower().endswith(".csv"):
            tmp = pd.read_csv(upl, encoding="latin-1")
            col = "message" if "message" in tmp.columns else tmp.columns[0]
            msgs += tmp[col].dropna().astype(str).tolist()
        else:
            msgs += [m.strip() for m in io.StringIO(upl.getvalue().decode("utf-8", errors="ignore")) if m.strip()]

    if st.button("Check all", type="primary", key="check_all"):
        if not msgs:
            st.warning("Add at least one message.")
        else:
            X = tfidf.transform([preprocess(m) for m in msgs])
            preds = model.predict(X)
            scores = [spam_score(model, X[i]) for i in range(X.shape[0])]
            out = pd.DataFrame({
                "Message": msgs,
                "Prediction": np.where(preds == 1, "SPAM", "HAM"),
                "Spam score": np.round(scores, 3),
            })
            c1, c2, c3 = st.columns(3)
            c1.metric("Messages checked", len(out))
            c2.metric("Spam found", int((preds == 1).sum()))
            c3.metric("Ham", int((preds == 0).sum()))
            st.dataframe(out, hide_index=True, width="stretch")
            st.download_button("Download results (CSV)", out.to_csv(index=False), "spam_results.csv")

# ---------------------------------------------------------------- Tab 3
with tab3:
    st.subheader("Performance on the test set (spam = positive class)")
    ordered = metrics.sort_values("F1-score", ascending=False).reset_index(drop=True)
    st.dataframe(
        ordered.style.format({c: "{:.2%}" for c in ["Accuracy", "Precision", "Recall", "F1-score"]}),
        hide_index=True, width="stretch",
    )
    st.caption("Recall = share of real spam that was caught. Precision = share of flagged messages that were really spam. "
               "F1 balances both.")

    c1, c2 = st.columns(2)
    with c1:
        st.write("**Metric comparison**")
        st.bar_chart(ordered.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-score"]])
    with c2:
        st.write(f"**Confusion matrix: {model_name}**")
        cm = cms[model_name]
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], ["ham", "spam"])
        ax.set_yticks([0, 1], ["ham", "spam"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
        plt.tight_layout()
        st.pyplot(fig)
        st.caption(f"Missed spam: {cm[1, 0]} | Genuine messages wrongly flagged: {cm[0, 1]}")

# ---------------------------------------------------------------- Tab 4
with tab4:
    st.subheader("About the dataset")
    counts = data["label"].value_counts()
    c1, c2, c3 = st.columns(3)
    c1.metric("Unique messages", f"{len(data):,}")
    c2.metric("Ham", f"{counts.get('ham', 0):,}")
    c3.metric("Spam", f"{counts.get('spam', 0):,}")
    st.bar_chart(counts)
    st.write("**Random sample**")
    st.dataframe(data.sample(10, random_state=None)[["label", "message"]], hide_index=True, width="stretch")