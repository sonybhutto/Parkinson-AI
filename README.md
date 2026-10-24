# Parkinson's Disease Prediction Using Machine Learning and Explainable AI

An evaluation of machine learning models for detecting Parkinson's disease from voice measurements, with subject-level data splitting to prevent data leakage and SHAP to interpret the model's predictions.

> **Research demonstration only.** This project is not a medical device and must not be used for diagnosis.

---

## Overview

The project builds a complete machine learning pipeline on the UCI Parkinson's dataset: loading the data, splitting it by subject, training and comparing eight classifiers, evaluating them on held-out subjects, explaining the predictions with SHAP, and serving the model through a Streamlit application.

The central issue is **data leakage**. The dataset contains several voice recordings from each person. If recordings are split at random, recordings from the same person end up in both the training and test sets, and the model can score well simply by recognising individual voices. In this project all splitting and cross-validation is done **by subject**.

## Key Findings

- Evaluated on **7 unseen subjects (43 recordings)**, the best model by accuracy was K-Nearest Neighbors, with accuracy 0.74 and F1-score 0.85.
- A trivial classifier that predicts "Parkinson's" for every recording would score accuracy 0.72 and F1-score 0.84 on the same test set. The best model is therefore only marginally better than this baseline.
- The SVM, used for the detailed evaluation and SHAP analysis, reached accuracy 0.63 and did not correctly identify any of the 12 healthy recordings in the test set.
- With only 32 subjects, voice measurements alone did not separate healthy and Parkinson's subjects reliably under subject-level evaluation. The value of the project lies in the evaluation methodology and in the interpretability analysis.

---

## Dataset

The project uses the UCI Parkinson's dataset, which contains biomedical voice measurements from people with and without Parkinson's disease.

| Item | Value |
|---|---|
| Recordings | 195 (48 healthy, 147 Parkinson's) |
| Unique subjects | 32 (8 healthy, 24 Parkinson's) |
| Recordings per subject | 6 or 7 |
| Voice-based features | 22 |
| Training set | 152 recordings from 25 subjects |
| Test set | 43 recordings from 7 subjects (12 healthy, 31 Parkinson's) |

The dataset is imbalanced: about 75% of recordings come from people with Parkinson's disease.

![Subject-level dataset statistics](figures/subject_distribution.png)

---

## Methodology

1. Load the dataset.
2. Extract subject IDs from the recording names.
3. Separate input features from target labels.
4. Split the data into training and test sets by subject using `GroupShuffleSplit`.
5. Scale the features where required.
6. Train eight classification models: Logistic Regression, Decision Tree, Random Forest, SVM, K-Nearest Neighbors, Naive Bayes, XGBoost and LightGBM.
7. Use subject-aware cross-validation with `GroupKFold` so that recordings from one subject never appear in different folds.
8. Evaluate the models on the held-out test subjects.
9. Interpret the SVM with SHAP.
10. Integrate the trained model into a Streamlit application.

---

## Results

### Model comparison on the held-out test subjects

![Model performance comparison](figures/model_comparison.png)

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Majority-class baseline (always "Parkinson's") | 0.72 | 0.72 | 1.00 | 0.84 | n/a |
| K-Nearest Neighbors | 0.74 | 0.74 | 1.00 | 0.85 | n/a |
| SVM | 0.63 | 0.69 | 0.87 | 0.77 | 0.608 |

K-Nearest Neighbors scored highest on accuracy and F1, but its recall of 1.00 comes from predicting Parkinson's for almost every test recording. Results for the other six models are in the figure above.

### Detailed evaluation of the SVM

The SVM was used for the confusion matrix, ROC curve and SHAP analysis.

| | Predicted healthy | Predicted Parkinson's |
|---|---|---|
| **Actually healthy** | 0 | 12 |
| **Actually Parkinson's** | 4 | 27 |

The SVM found 27 of 31 Parkinson's recordings (recall 0.87), but classified all 12 healthy recordings as Parkinson's (specificity 0.00). Its ROC-AUC of 0.608 is only slightly above chance (0.5).

![Confusion matrix](figures/confusion_matrix.png)
![ROC curve](figures/roc_curve.png)

These results show why subject-level evaluation matters: a random split of recordings would put the same people in both sets and would be expected to give much more optimistic numbers than the model can achieve on new people.

---

## Explainable AI (SHAP)

SHAP (SHapley Additive exPlanations) was used to examine which features drive the SVM's predictions. The analysis includes global feature importance, a summary plot, and a waterfall plot for an individual prediction.

![Global SHAP feature importance](figures/shap_global_importance.png)

The most influential features were MDVP:APQ, PPE, spread1, NHR, D2, spread2, MDVP:Fo(Hz), RPDE, MDVP:PPQ and HNR. These measure variation in voice amplitude and pitch, noise in the voice signal, and nonlinear complexity of the voice signal.

![SHAP summary plot](figures/shap_summary_plot.png)

In the summary plot, higher values of MDVP:APQ, PPE, spread1, D2 and spread2 pushed predictions towards Parkinson's, while higher values of MDVP:Fo(Hz) pushed them the other way. NHR also showed a negative effect at high values, which is the opposite of what might be expected for a noise measure. This may be related to correlations between the features, and it is one reason to treat the explanations with caution.

![SHAP waterfall plot for one prediction](figures/shap_waterfall.png)

The waterfall plot shows how each feature moved a single recording's prediction away from the average model output.

SHAP describes what the model relies on. It does not show what causes the disease.

---

## Limitations

- **Small dataset.** There are only 32 subjects, and the test set contains 7. A single subject can change the test results substantially, so all test metrics have high variance.
- **Class imbalance.** About 75% of recordings are from people with Parkinson's, so accuracy alone is misleading. This is why the majority-class baseline is reported.
- **Limited generalisation.** On unseen subjects the models did little better than predicting the majority class, and the SVM misclassified every healthy test recording.
- **Interpretation caution.** Because test performance is modest and features are correlated, the SHAP results describe this model and should not be read as clinical findings.
- **Not for clinical use.** The project is a research and learning demonstration.

---

## Streamlit Application

The interactive application is in `app/streamlit_app.py` and lets users interact with the trained model.

To run it locally:

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

---

## Repository Structure

```
.
├── app/               Streamlit application
├── data/              Dataset
├── figures/           Evaluation and SHAP figures
├── models/            Trained model files
├── src/               Source code for the pipeline
├── requirements.txt   Python dependencies
└── README.md
```

---

## Tools

Python, pandas, NumPy, scikit-learn, XGBoost, LightGBM, SHAP, Matplotlib, Streamlit.

## Author

Sony Gul Jan Bhutto, Computer Science student at Mehran University of Engineering & Technology (MUET), Pakistan.
[LinkedIn](https://www.linkedin.com/in/sony-gul-jan-bhutto-13061833b) | [GitHub](https://github.com/sonybhutto)
