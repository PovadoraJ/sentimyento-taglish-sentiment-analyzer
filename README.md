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

## Next steps
Retrain locally, try a linear SVM and cross-validation, test once on the official test
set, and improve the app (low-confidence flag, cleaner keyword list).
