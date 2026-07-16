# 🛡️ Phishing Email Detector

A machine learning system that classifies emails as **phishing** or **legitimate**, combining TF-IDF text vectorization with hand-engineered features (URL patterns, suspicious keywords, digit density). Built as an end-to-end pipeline — from raw email data to a live, explainable web app — with a lightweight extension exploring Urdu-language phishing detection for the Pakistani market.

**[Live Demo Screenshot / GIF here]**

---

## Overview

Phishing remains one of the most common attack vectors in cybersecurity, and most public detection tools are built and evaluated almost exclusively on English-language corpora. This project builds a complete phishing classifier on a large public English dataset, compares three ML models, adds model explainability (so predictions aren't a black box), and includes an initial proof-of-concept for detecting Urdu/Roman-Urdu phishing patterns — a gap relevant to the Pakistani digital threat landscape.

## Features

- **Text + structural feature pipeline**: TF-IDF vectorization (500 features) combined with 5 hand-engineered features — URL count, average URL length, suspicious keyword presence, digit density, and word count
- **Three trained models** for comparison: Logistic Regression, Random Forest, XGBoost
- **Model explainability**: global feature importance ranking plus live, per-email "why was this flagged" word-level explanations
- **Urdu/Roman-Urdu keyword detection**: a proof-of-concept bilingual extension, evaluated on a hand-crafted test set
- **Interactive Streamlit app**: paste any email, pick a model, get an instant classification with confidence score and explanation

## Dataset

- **Source**: [Phishing Email Dataset](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) by Naser Abdullah Alam (Kaggle), a merged collection built from Enron, SpamAssassin, Nazario, CEAS, Ling, and Nigerian Fraud corpora
- **Size**: 82,486 emails (82,078 after de-duplication) — 42,891 phishing, 39,595 legitimate (balanced)
- **Columns**: `text_combined` (raw email text), `label` (0 = legitimate, 1 = phishing)

Note: the published dataset has punctuation and URL structure pre-stripped by its creator (no `!`, no `://`), which required adapting feature-extraction logic to detect merged URL tokens (e.g. `httpexamplecom`) rather than standard URL patterns.

## Pipeline

1. **Cleaning**: lowercasing, whitespace normalization, duplicate removal
2. **Feature engineering**: URL count, average URL-token length, suspicious keyword flag, digit count, word count
3. **Vectorization**: TF-IDF (500 features, alphabetic tokens only, English stop words removed)
4. **Feature combination**: TF-IDF matrix + scaled manual features → 505-dimension input
5. **Train/test split**: 80/20, stratified by label
6. **Model training**: Logistic Regression, Random Forest, XGBoost
7. **Evaluation**: accuracy, precision, recall, F1, confusion matrix

## Results

| Model | Accuracy | Phishing Precision | Phishing Recall | Phishing F1 |
|---|---|---|---|---|
| Logistic Regression | 95.2% | 95% | 96% | 95% |
| **Random Forest** | **97.8%** | **98%** | **98%** | **98%** |
| XGBoost | 97.2% | 97% | 98% | 97% |

**Random Forest performs best** on this feature set, narrowly outperforming XGBoost despite XGBoost's typical reputation as the stronger default — a useful reminder that "state of the art" isn't universal, and empirical comparison matters more than assumption. Phishing recall (catching real phishing emails) was prioritized as the more security-relevant metric over raw accuracy.

## Explainability

Rather than using SHAP (found to be computationally prohibitive on this feature set — see *Limitations*), explainability was implemented via:

1. **Global feature importance** (Random Forest's built-in `feature_importances_`), revealing which words and features the model relies on most overall
2. **Per-email explanation**: at prediction time, the app intersects the words present in the submitted email with the model's global importance ranking, surfacing the specific words that most influenced that prediction — live, in under a second

**Notable finding**: feature importance analysis revealed the model partly relies on dataset-specific artifacts (e.g., "enron", "vince" — names tied to the Enron corpus used for legitimate examples) alongside genuine phishing indicators (URL count, digit count, keyword flags, words like "click" and "money"). This suggests the model may not generalize perfectly to email corpora outside this dataset's sources — a known limitation of training on merged public datasets, and worth flagging rather than hiding.

## Urdu-Language Extension

As a proof-of-concept for underserved-language phishing detection, a keyword-based Urdu/Roman-Urdu suspicious-phrase detector was built and evaluated on a hand-crafted 30-example test set (15 phishing, 15 legitimate, covering both Roman Urdu and Urdu script).

- **Initial keyword list**: 83% accuracy, 67% phishing recall — missed phishing messages using phrasing not in the fixed keyword list
- **Expanded keyword list** (after error analysis): 100% accuracy on the same test set

This 100% figure reflects convergence to that specific test set's phrasing rather than generalized performance — the keyword list was expanded in direct response to observed misses, so this is not held-out validation. It demonstrates feasibility of keyword-based Urdu detection while highlighting the core limitation of keyword approaches generally: they require exhaustive phrase coverage and don't generalize to novel wording the way the statistical (TF-IDF) approach does for English. A larger, independently-labeled Urdu phishing corpus would be needed to properly validate this feature and to train a statistical (rather than keyword) Urdu model.

## Tech Stack

- **Language**: Python 3.11
- **ML**: scikit-learn (Logistic Regression, Random Forest, TF-IDF), XGBoost
- **Data handling**: pandas, NumPy, SciPy (sparse matrices)
- **App/UI**: Streamlit
- **Visualization**: Matplotlib

## Project Structure

```
phishing_project/
├── data/                          # Dataset CSVs (not included — see Dataset section)
├── notebook/
│   └── phishing_detection.ipynb   # Full pipeline: cleaning → features → training → evaluation
├── app/
│   └── app.py                     # Streamlit web app
├── random_forest_model.pkl        # Trained models (generated by notebook)
├── xgboost_model.pkl
├── logistic_regression_model.pkl
├── tfidf_vectorizer.pkl
├── feature_scaler.pkl
└── README.md
```

## How to Run

1. Clone this repository and install dependencies:
   ```
   pip install pandas scikit-learn xgboost streamlit joblib scipy matplotlib
   ```
2. Download the [dataset](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) and place `phishing_email.csv` in the `data/` folder
3. Run the notebook (`notebook/phishing_detection.ipynb`) end-to-end to train and save the models
4. Launch the app:
   ```
   cd app
   streamlit run app.py
   ```
5. Open `http://localhost:8501` and paste an email to test

## Limitations

- **English-only core model**: the primary TF-IDF pipeline was trained exclusively on English-language emails; the Urdu extension is a keyword-based proof-of-concept, not a statistically trained model
- **Dataset artifacts**: some feature importance is tied to source-corpus artifacts (e.g., Enron-specific names) rather than universal phishing signals
- **SHAP explainability was not used**: SHAP's `TreeExplainer` proved computationally impractical on this feature set (505 dimensions, 100-tree Random Forest) within available compute; feature-importance-based explanation was used as a faster, functionally similar alternative
- **No sender-reputation or spelling-mistake features**: scoped out to keep the feature set interpretable and fast; noted as potential future additions
- **Urdu test set is small** (n=30, hand-crafted): results should be read as a feasibility demonstration, not a validated benchmark

## Future Work

- Expand the Urdu dataset with real, independently-labeled phishing examples (SMS/WhatsApp-style scams common in Pakistan) and retrain as a statistical model rather than keyword matching
- Add sender-reputation and spelling-mistake features
- Explore BERT-based classification for comparison against TF-IDF
- Revisit SHAP with a depth-limited model variant for full per-prediction explainability

## Author

Malaika Adnan — BS Computer Science, SZABIST Islamabad. Junior Research Scientist, AIEYS. Research interests in AI/ML applied to cybersecurity, with a focus on explainability and underserved-language security tooling for the Pakistani market.
