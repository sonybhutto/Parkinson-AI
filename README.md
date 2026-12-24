
# Parkinson's Disease Classification from Voice: Data Leakage and Explainable AI

A study of how data splitting affects the measured performance of machine learning models that classify Parkinson's disease using voice measurements.

> **Research demonstration only.** This project is not a medical device and must not be used for diagnosis.

---

## Overview

The dataset contains multiple voice recordings from each person. If recordings are split randomly, the same person can appear in both training and test sets. This causes data leakage and can make model performance appear better than it actually is on unseen people.

This project investigates that problem by comparing record-wise and subject-wise evaluation. It also uses SHAP (SHapley Additive exPlanations) to examine model predictions.

## Key Findings

- Random record-wise splitting can produce overly optimistic performance because recordings from the same person may appear in both training and test sets.
- Subject-wise splitting prevents this leakage by keeping each person's recordings together.
- The best model on the corrected hold-out evaluation was K-Nearest Neighbors, with an F1-score of approximately 0.85.
- A majority-class baseline achieved an F1-score of approximately 0.84, showing that the improvement was limited.
- Subject-level evaluation revealed substantial limitations in generalisation to unseen individuals.

### Random vs Subject-wise Cross-Validation

Repeated 5-fold cross-validation (20 repeats):

| Model | ROC-AUC, random split | ROC-AUC, subject-wise split | Specificity, subject-wise |
|---|---:|---:|---:|
| Logistic Regression | 0.90 | 0.79 | 0.55 |
| Random Forest | 0.96 | 0.77 | 0.37 |
| Linear SVM | 0.89 | 0.75 | 0.54 |
| K-Nearest Neighbors | 0.97 | 0.75 | 0.35 |
| RBF SVM | 0.93 | 0.70 | 0.49 |

![Random vs subject-wise split](figures/leakage_comparison.png)

These results demonstrate why evaluation methodology matters. The repeated cross-validation results and held-out test results measure different aspects of model performance.

To reproduce the repeated evaluation:

```bash
python src/robust_evaluation.py
```

---

## Dataset

The project uses the [UCI Parkinson's Disease Dataset](https://archive.ics.uci.edu/dataset/174/parkinsons), originally introduced by Little et al.

| Item | Value |
|---|---|
| Recordings | 195 |
| Healthy recordings | 48 |
| Parkinson's recordings | 147 |
| Unique subjects | 32 |
| Healthy subjects | 8 |
| Parkinson's subjects | 24 |
| Voice features | 22 |
| Training set | 152 recordings from 25 subjects |
| Test set | 43 recordings from 7 subjects |

The dataset is imbalanced, with approximately 75% of recordings belonging to people with Parkinson's disease.

UCI's dataset description mentions 31 participants, while the supplied data file contains 32 unique subject IDs.

![Subject-level dataset statistics](figures/subject_distribution.png)

---

## Methodology

The project follows these steps:

1. Load and preprocess the UCI Parkinson's dataset.
2. Extract subject IDs from recording names.
3. Separate input features from target labels.
4. Compare record-wise and subject-wise evaluation.
5. Use `GroupShuffleSplit` to create training and test sets without subject overlap.
6. Scale features where required.
7. Train and compare eight classification algorithms:
   - Logistic Regression
   - Decision Tree
   - Random Forest
   - Support Vector Machine (SVM)
   - K-Nearest Neighbors
   - Naive Bayes
   - XGBoost
   - LightGBM
8. Apply subject-aware cross-validation using `GroupKFold`.
9. Evaluate models on held-out subjects.
10. Apply SHAP to interpret model predictions.
11. Integrate the trained model into a Streamlit application.

---

## Model Evaluation

### Model comparison on the held-out test subjects

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Majority-class baseline | 0.72 | 0.72 | 1.00 | 0.84 | N/A |
| K-Nearest Neighbors | 0.74 | 0.74 | 1.00 | 0.85 | N/A |
| SVM | 0.63 | 0.69 | 0.87 | 0.77 | 0.608 |

![Model performance comparison](figures/model_comparison.png)

K-Nearest Neighbors achieved the highest accuracy and F1-score. However, its recall of 1.00 indicates that it predicted Parkinson's for almost every test recording. Its performance was only marginally better than the majority-class baseline.

### Detailed SVM Evaluation

The SVM was selected for detailed evaluation and SHAP analysis.

| Actual / Predicted | Healthy | Parkinson's |
|---|---:|---:|
| Healthy | 0 | 12 |
| Parkinson's | 4 | 27 |

The model identified 27 of 31 Parkinson's recordings but misclassified all 12 healthy recordings.

Its ROC-AUC of 0.608 was only slightly above chance.

![Confusion matrix](figures/confusion_matrix.png)

![ROC curve](figures/roc_curve.png)

These results demonstrate the difficulty of generalising to unseen subjects using this small dataset.

---

## Explainable AI (SHAP)

SHAP (SHapley Additive exPlanations) was used to investigate which voice features influenced the SVM's predictions.

The analysis includes:

- Global feature importance.
- SHAP summary plot.
- Individual prediction waterfall plot.

![Global SHAP feature importance](figures/shap_global_importance.png)

The influential features included:

- MDVP:APQ
- PPE
- spread1
- NHR
- D2
- spread2
- MDVP:Fo(Hz)
- RPDE
- MDVP:PPQ
- HNR

These features represent different characteristics of voice measurements, including amplitude and pitch variation, noise, and nonlinear signal complexity.

![SHAP summary plot](figures/shap_summary_plot.png)

The summary plot illustrates how different feature values influence the model's predictions.

![SHAP waterfall plot](figures/shap_waterfall.png)

The waterfall plot explains how individual features contribute to a particular prediction relative to the model's average output.

SHAP explains what the model relies on; it does not establish what causes Parkinson's disease.

Because test performance is modest and features may be correlated, these explanations should be interpreted cautiously rather than as clinical findings.

---

## Limitations

- **Small dataset:** Only 32 subjects are available, and the hold-out test set contains just 7 subjects. A single subject can substantially affect the results.
- **Class imbalance:** Approximately 75% of recordings belong to people with Parkinson's disease, making accuracy alone misleading.
- **Limited generalisation:** Models perform only marginally better than the majority-class baseline on unseen subjects.
- **Interpretation caution:** SHAP explanations describe model behaviour and are not clinical evidence.
- **No external validation:** The models have not been validated on an independent dataset.
- **Not for clinical use:** This project is a research and learning demonstration, not a diagnostic system.

---

## Streamlit Application

The interactive application is located at `app/streamlit_app.py`.

To run it locally:

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

---

## Repository Structure

```text
.
├── app/               Streamlit application
├── data/              Dataset
├── figures/           Evaluation and SHAP figures
├── models/            Trained model files
├── src/               Source code and evaluation pipeline
├── requirements.txt   Python dependencies
└── README.md
```

---

## Tools and Technologies

Python, pandas, NumPy, scikit-learn, XGBoost, LightGBM, SHAP, Matplotlib, and Streamlit.

## Author

Sony Gul Jan Bhutto  
Computer Science Student  
Mehran University of Engineering & Technology (MUET), Pakistan.

[LinkedIn](https://www.linkedin.com/in/sony-gul-jan-bhutto-13061833b) | [GitHub](https://github.com/sonybhutto)
