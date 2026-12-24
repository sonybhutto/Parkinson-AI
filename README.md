# Parkinson's Disease Classification from Voice: Data Leakage and Explainable AI

A study of how data splitting changes the measured performance of machine learning models that classify Parkinson's disease from voice measurements.

> **Research demonstration only.** This project is not a medical device and must not be used for diagnosis.

## Overview

The dataset has several voice recordings from each person. If recordings are split at random, the same person can appear in both training and test data, so the scores look better than they would be for new people. This project compares random (record-wise) splitting with subject-wise splitting.

## Key Findings

Repeated 5-fold cross-validation (20 repeats):

| Model | ROC-AUC, random split | ROC-AUC, subject-wise split | Specificity, subject-wise |
|---|---|---|---|
| Logistic Regression | 0.90 | 0.79 | 0.55 |
| Random Forest | 0.96 | 0.77 | 0.37 |
| Linear SVM | 0.89 | 0.75 | 0.54 |
| K-Nearest Neighbors | 0.97 | 0.75 | 0.35 |
| RBF SVM | 0.93 | 0.70 | 0.49 |

- Random splitting inflates performance.
- With subject-wise splitting there is still some signal, but specificity is low. The models are **not suitable for diagnosis**.

![Random vs subject-wise split](figures/leakage_comparison.png)

These runs use fixed model settings, with balanced class weights where supported. Reproduce them with `python src/robust_evaluation.py`.

## Dataset

[UCI Parkinson's dataset](https://archive.ics.uci.edu/dataset/174/parkinsons) (Little et al.)

| Item | Value |
|---|---|
| Recordings | 195 (48 healthy, 147 Parkinson's) |
| Subject IDs | 32 (8 healthy, 24 Parkinson's) |
| Voice features | 22 |
| Hold-out split | 152 training and 43 test recordings (25 and 7 subjects) |

UCI's description says 31 people; the data file contains 32 subject IDs.

![Subject-level dataset statistics](figures/subject_distribution.png)

## Model tuning and hold-out test

`src/models.py` tunes eight classifiers with subject-level stratified 5-fold cross-validation and selects one by Macro-F1. The selected model is an RBF SVM (cross-validation Macro-F1 0.72, standard deviation 0.18).

![Model comparison](figures/model_comparison.png)

On the hold-out test set it reached accuracy 0.60, balanced accuracy 0.42 and ROC-AUC 0.35, and classified all 12 healthy recordings as Parkinson's. The test set has only 2 healthy people, so this result is very unstable.

## Explainability

SHAP can be used to inspect the selected model (`src/explainability.py`). Because test performance is poor and many features are highly correlated, SHAP results should not be read as clinical findings.

## Limitations

- Small dataset with only 8 healthy subjects.
- About 75% of recordings are from people with Parkinson's.
- One dataset, with no external validation.
- Not for clinical use.

## How to run

```bash
pip install -r requirements.txt
python src/preprocessing.py
python src/models.py
python src/evaluation.py
python src/robust_evaluation.py
streamlit run app/streamlit_app.py
```

## Tools

Python, pandas, NumPy, scikit-learn, XGBoost, LightGBM, SHAP, Matplotlib, Streamlit.

## Author

Gul Jan Bhutto, BS Computer Science student at Mehran University of Engineering & Technology (MUET), Pakistan.
[LinkedIn](https://www.linkedin.com/in/sony-gul-jan-bhutto-13061833b) | [GitHub](https://github.com/sonybhutto)
