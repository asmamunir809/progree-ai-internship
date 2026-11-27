"""
Task 2: Multi-Class Text Sentiment Classifier
Pipeline: clean text -> remove stop-words -> lemmatize -> TF-IDF -> Logistic Regression -> F1-score

Dataset: Kaggle "Twitter US Airline Sentiment" -> Tweets.csv
         columns used: 'text' and 'airline_sentiment' (negative / neutral / positive)
Put Tweets.csv in the same folder as this file.
If the file is not found, a tiny demo dataset is used just so the code runs.
"""

import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             f1_score)
from sklearn.model_selection import train_test_split

# ---------- 1. Setup ----------
for pkg in ["stopwords", "wordnet", "omw-1.4"]:
    nltk.download(pkg, quiet=True)

DATA_FILE = "Tweets.csv"
TEXT_COL = "text"
LABEL_COL = "airline_sentiment"

# ---------- 2. Load data ----------
# Order: 1) Tweets.csv if present  2) auto-download tweet_eval (no account needed)  3) tiny demo data
df = None
if os.path.exists(DATA_FILE):
    df = pd.read_csv(DATA_FILE)[[TEXT_COL, LABEL_COL]].dropna()
    print(f"Loaded {len(df)} rows from {DATA_FILE}")
else:
    try:
        from datasets import load_dataset
        ds = load_dataset("cardiffnlp/tweet_eval", "sentiment")
        names = ds["train"].features["label"].names   # negative, neutral, positive
        parts = [pd.DataFrame(ds[sp]) for sp in ds.keys()]
        df = pd.concat(parts, ignore_index=True)
        df = df.rename(columns={"text": TEXT_COL})
        df[LABEL_COL] = df["label"].map(lambda i: names[i])
        df = df[[TEXT_COL, LABEL_COL]].dropna()
        print(f"Loaded {len(df)} rows from tweet_eval (sentiment) via Hugging Face")
    except Exception as e:
        print("Could not download tweet_eval:", e)
        df = None

if df is None:
    print("Using tiny demo data (results will not be meaningful)")
    demo = [
        ("I love this, absolutely amazing service", "positive"),
        ("Great flight, the staff were so helpful", "positive"),
        ("Best experience ever, thank you", "positive"),
        ("Very happy with everything, will fly again", "positive"),
        ("Fantastic and smooth journey", "positive"),
        ("Terrible service, I am so angry", "negative"),
        ("Worst flight ever, delayed for hours", "negative"),
        ("They lost my luggage and nobody cared", "negative"),
        ("Awful experience, never again", "negative"),
        ("Rude staff and dirty seats", "negative"),
        ("The flight departs at 5 pm", "neutral"),
        ("I booked a ticket for Monday", "neutral"),
        ("Checking the baggage policy", "neutral"),
        ("Boarding gate is number 12", "neutral"),
        ("Need to change my seat number", "neutral"),
    ] * 4
    df = pd.DataFrame(demo, columns=[TEXT_COL, LABEL_COL])

# ---------- 3. Preprocessing ----------
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|@\w+", " ", text)   # remove links and @mentions
    text = re.sub(r"[^a-z\s]", " ", text)        # keep only letters
    tokens = [w for w in text.split() if w not in stop_words]   # stop-word removal
    tokens = [lemmatizer.lemmatize(w) for w in tokens]          # lemmatization
    return " ".join(tokens)


df["clean_text"] = df[TEXT_COL].astype(str).apply(preprocess)
print("\nBefore:", df[TEXT_COL].iloc[0])
print("After :", df["clean_text"].iloc[0])

# ---------- 4. Train / test split ----------
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df[LABEL_COL],
    test_size=0.2, random_state=42, stratify=df[LABEL_COL])

# ---------- 5. TF-IDF ----------
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

# ---------- 6. Model ----------
model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train_vec, y_train)
y_pred = model.predict(X_test_vec)

# ---------- 7. Evaluation (F1-score) ----------
print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred))
print("Macro F1   :", round(f1_score(y_test, y_pred, average="macro"), 4))
print("Weighted F1:", round(f1_score(y_test, y_pred, average="weighted"), 4))

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, cmap="Blues")
ax.set_title("Confusion Matrix - Sentiment Classifier")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("Saved confusion_matrix.png")

# ---------- 8. Try your own sentences ----------
samples = ["The service was wonderful, thank you!",
           "My flight was cancelled and nobody helped me",
           "What time does the counter open?"]
preds = model.predict(tfidf.transform([preprocess(s) for s in samples]))
print("\n=== Custom predictions ===")
for s, p in zip(samples, preds):
    print(f"{p:9s} <- {s}")
