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


def predict(text):
    cleaned = clean_text(text)
    vec = tfidf.transform([cleaned])
    probs = model.predict_proba(vec)[0]
    idx = int(probs.argmax())

    # Words that pushed the prediction toward the chosen class
    names = tfidf.get_feature_names_out()
    row = vec.toarray()[0]
    contribution = row * model.coef_[idx]
    top = np.argsort(contribution)[::-1][:5]
    words = [str(names[i]) for i in top if contribution[i] > 0]

    return {
        "label": LABELS[idx],
        "confidence": round(float(probs[idx]) * 100, 1),
        "scores": {LABELS[i]: round(float(probs[i]) * 100, 1) for i in range(3)},
        "words": words,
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