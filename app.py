import re
import numpy as np
import joblib
from flask import Flask, render_template, request

app = Flask(__name__)

# Load the trained model and the TF-IDF vectorizer saved from Colab
model = joblib.load("sentimyento_model.pkl")
tfidf = joblib.load("sentimyento_tfidf.pkl")
LABELS = ["Negative", "Neutral", "Positive"]


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def top_features(vec, idx, names, n=5):
    contribution = vec.toarray()[0] * model.coef_[idx]

    def pick(order):
        return [(str(names[i]), float(contribution[i])) for i in order[:20] if contribution[i] != 0]

    support = [c for c in pick(np.argsort(contribution)[::-1]) if c[1] > 0]
    against = [c for c in pick(np.argsort(contribution)) if c[1] < 0]

    def dedupe(items):
        # drop a single word if it is already part of a shown phrase
        phrases = [w for w, _ in items if " " in w]
        keep = [w for w, _ in items if " " in w or not any(w in p.split() for p in phrases)]
        return keep[:n]

    return dedupe(support), dedupe(against)

def predict(text):
    cleaned = clean_text(text)
    vec = tfidf.transform([cleaned])
    probs = model.predict_proba(vec)[0]
    idx = int(probs.argmax())
    names = tfidf.get_feature_names_out()
    support, against = top_features(vec, idx, names)
    ranked = sorted(probs, reverse=True)
    return {
        "label": LABELS[idx],
        "confidence": round(float(probs[idx]) * 100, 1),
        "scores": {LABELS[i]: round(float(probs[i]) * 100, 1) for i in range(3)},
        "words": support,
        "against": against,
        "low_confidence": float(ranked[0] - ranked[1]) < 0.15,
    }


@app.route("/", methods=["GET", "POST"])
def home():
    result, error, review = None, None, ""
    if request.method == "POST":
        review = request.form.get("review", "").strip()
        if review:
            result = predict(review)
        else:
            error = "Please type or paste a review first."
    return render_template("index.html", result=result, review=review, error=error)


if __name__ == "__main__":
    app.run(debug=True)