# Sentimyento: A Machine Learning-Based Sentiment Analyzer for Taglish Customer Reviews

Mini-Project, Intelligent Systems 2 (Checkpoint 2)

Jennifer S. Povadora, Cebu Institute of Technology – University

## What it does
Sentimyento reads a Taglish (Filipino-English) customer review and classifies it as
Positive, Neutral, or Negative. It uses TF-IDF features (single words and two-word pairs)
with Logistic Regression as the main model and Naive Bayes as the baseline. A simple
Flask web app shows the predicted label, a confidence score, and the words that
influenced the result.

## Videos
- [Checkpoint 2 presentation video (Teams recording, CIT-U account required)](https://cebuinstituteoftechnology-my.sharepoint.com/:v:/g/personal/jennifer_povadora_cit_edu/IQBkqeoADqHqQrASjQaovXraAeVHUHi_wCutb1-hsGFQOzQ?nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJTdHJlYW1XZWJBcHAiLCJyZWZlcnJhbFZpZXciOiJTaGFyZURpYWxvZy1MaW5rIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXcifX0%3D&e=0vdX0i)
- [Final presentation video (Teams recording, CIT-U account required)](https://cebuinstituteoftechnology-my.sharepoint.com/:v:/r/personal/jennifer_povadora_cit_edu/_layouts/15/stream.aspx?id=%2Fpersonal%2Fjennifer_povadora_cit_edu%2FDocuments%2FRecordings%2FSentimyento%20Taglish%20Sentiment%20Analyzer%20%E2%80%93%20Final%20Video%20Presentation%20-%20PovadoraJ-20261212_092431-Meeting%20Recording.mp4&nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJTdHJlYW1XZWJBcHAiLCJyZWZlcnJhbFZpZXciOiJTaGFyZURpYWxvZy1MaW5rIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXcifX0%3D&share=cQrgR8QznqK9T7BWaqahpzkgEgUC5LE7ao3sve8K9t42DMWSyQ)

## Contents
- `Sentimyento_Checkpoint2.ipynb`: Colab notebook (data loading, cleaning, TF-IDF, training, evaluation)
- `app.py` and `templates/index.html`: Flask prototype (runs locally)
- `sentimyento_model.pkl` and `sentimyento_tfidf.pkl`: saved model and TF-IDF vectorizer

## Results so far (validation set)
| Model | Accuracy | Macro F1 |
|---|---|---|
| Naive Bayes (baseline) | 0.8072 | 0.8092 |
| Logistic Regression | 0.8134 | 0.8151 |

The official test set is kept untouched for the final evaluation.

## Run the app locally
```
pip install flask joblib numpy scikit-learn
python app.py
```
Then open http://127.0.0.1:5000 in a browser.

Note: the model files were created in Colab with scikit-learn 1.6.1. The app was run on
Python 3.14 with scikit-learn 1.8.0, so a version warning may appear. A test review gave
the same result as in the notebook.

## Dataset
FiReCS (Cosme & De Leon, 2024), CC BY 4.0:
https://huggingface.co/datasets/ccosme/FiReCS

## Improvements after the proposal critique

- **Negation:** TF-IDF uses word pairs (`ngram_range=(1,2)`). Pairs like "hindi maganda" are kept in the vocabulary (399 negation-initial pairs), and the model gives them the opposite sign from the single word "maganda". The Flask app now shows words that push for and against the prediction.
- **Mixed reviews:** Mixed reviews appear in all three classes. By inspection, Neutral mostly holds praise with a small flaw, while Negative holds reviews where the flaw is the main point. Some Neutral errors are label ambiguity, not model failure. The FiReCS dataset card (Cosme & De Leon, 2024) describes three annotators, with a third resolving disagreements (Krippendorff's alpha 0.83), but gives no written rule for mixed reviews. The convention described here is therefore an observation from sample inspection, not a stated annotation rule.
- **Informal text:** Elongation reduction (3+ repeated characters become 2), `sublinear_tf=True` and `min_df=2` are used. Experiments (unigram, (1,3), min_df 1/3/5, no elongation reduction, slang normalization, character n-grams) changed validation accuracy by at most about 1.2 points, within random variation, so the original settings were kept.
- **Baseline comparison (validation set, 1,468 reviews):** Naive Bayes 0.8072 accuracy / 0.8092 macro-F1; Logistic Regression 0.8134 / 0.8151. The gap is small. Most errors (255 of 274 for Logistic Regression) involve the Neutral class.
- **Official test set (used once, 3,147 reviews):** Logistic Regression 0.8027 accuracy / 0.8053 macro-F1, about one point below validation.
- **Error analysis:** Reviews with a negation word had slightly lower accuracy (0.791) than reviews without one (0.832).

## Next steps
Retrain locally with a training script, try a linear SVM and cross-validation, and expand the slang normalization list.
