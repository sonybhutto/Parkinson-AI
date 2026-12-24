
"""
Machine Learning Models for Parkinson's Disease Detection
Subject-Level Stratified Cross-Validation and Hyperparameter Tuning

Research Project:
Explainable AI for Parkinson's Disease Detection
using Machine Learning

Author: Gul Jan
Date: December 2026
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")

os.makedirs("models", exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

def load_processed_data():

    print("Loading processed data...")

    X_train = pd.read_csv("data/processed/X_train.csv")
    X_test = pd.read_csv("data/processed/X_test.csv")

    y_train = pd.read_csv(
        "data/processed/y_train.csv"
    ).values.ravel()

    y_test = pd.read_csv(
        "data/processed/y_test.csv"
    ).values.ravel()

    subject_train = pd.read_csv(
        "data/processed/subject_train.csv"
    ).values.ravel()

    subject_test = pd.read_csv(
        "data/processed/subject_test.csv"
    ).values.ravel()

    # Validate dimensions

    if not (
        len(X_train) == len(y_train) == len(subject_train)
    ):
        raise ValueError(
            "Training features, labels and subject IDs "
            "have different lengths."
        )

    if not (
        len(X_test) == len(y_test) == len(subject_test)
    ):
        raise ValueError(
            "Test features, labels and subject IDs "
            "have different lengths."
        )

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError(
            "Training and test feature columns do not match."
        )

    if X_train.isnull().any().any() or X_test.isnull().any().any():
        raise ValueError(
            "Missing values detected in the feature data."
        )

    if not np.isfinite(X_train.to_numpy()).all():
        raise ValueError(
            "Non-finite values detected in training features."
        )

    if not np.isfinite(X_test.to_numpy()).all():
        raise ValueError(
            "Non-finite values detected in test features."
        )

    print(
        f"Training: {X_train.shape[0]} samples "
        f"from {len(np.unique(subject_train))} subjects"
    )

    print(
        f"Test: {X_test.shape[0]} samples "
        f"from {len(np.unique(subject_test))} subjects"
    )

    print(
        f"Number of features: {X_train.shape[1]}"
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        subject_train,
        subject_test
    )


# ============================================================
# SUBJECT-LEVEL STRATIFIED CROSS-VALIDATION
# ============================================================

def create_cv_splits(X_train, y_train, subject_train):

    print("\nCreating subject-level stratified CV splits...")

    n_splits = 5

    # --------------------------------------------------------
    # CHECK SUBJECT LABEL CONSISTENCY
    # --------------------------------------------------------

    subject_table = pd.DataFrame({
        "subject": subject_train,
        "label": y_train
    })

    subject_label_counts = (
        subject_table.groupby("subject")["label"].nunique()
    )

    if (subject_label_counts > 1).any():

        raise ValueError(
            "Some subjects have inconsistent class labels."
        )

    subject_table = subject_table.drop_duplicates(
        subset="subject"
    ).reset_index(drop=True)

    print("Subject label consistency check passed.")

    classes = np.unique(y_train)

    if len(classes) != 2 or not np.array_equal(classes, [0, 1]):

        raise ValueError(
            "Expected binary labels encoded as 0 and 1."
        )

    print("\nSubject distribution in training data:")

    print(
        subject_table["label"].value_counts().sort_index()
    )

    # --------------------------------------------------------
    # CHECK NUMBER OF INDEPENDENT SUBJECTS
    # --------------------------------------------------------

    subject_class_counts = (
        subject_table["label"].value_counts()
    )

    for class_label in classes:

        count = subject_class_counts.get(class_label, 0)

        print(
            f"Class {class_label}: "
            f"{count} independent training subjects"
        )

        if count < n_splits:

            raise ValueError(
                f"Class {class_label} has only {count} subjects. "
                f"At least {n_splits} are required."
            )

    # --------------------------------------------------------
    # STRATIFY SUBJECTS, NOT INDIVIDUAL RECORDINGS
    # --------------------------------------------------------

    subject_cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42
    )

    cv_splits = []

    for fold, (subject_train_idx, subject_val_idx) in enumerate(
        subject_cv.split(
            subject_table["subject"],
            subject_table["label"]
        ),
        start=1
    ):

        train_subjects = subject_table.iloc[
            subject_train_idx
        ]["subject"].to_numpy()

        val_subjects = subject_table.iloc[
            subject_val_idx
        ]["subject"].to_numpy()

        # Map subject assignments back to all recordings

        train_idx = np.flatnonzero(
            np.isin(subject_train, train_subjects)
        )

        val_idx = np.flatnonzero(
            np.isin(subject_train, val_subjects)
        )

        # ----------------------------------------------------
        # CHECK SUBJECT LEAKAGE
        # ----------------------------------------------------

        train_subject_set = set(subject_train[train_idx])
        val_subject_set = set(subject_train[val_idx])

        if train_subject_set.intersection(val_subject_set):

            raise ValueError(
                f"Subject leakage detected in fold {fold}."
            )

        # ----------------------------------------------------
        # CHECK BOTH CLASSES
        # ----------------------------------------------------

        train_classes = np.unique(y_train[train_idx])
        val_classes = np.unique(y_train[val_idx])

        if len(train_classes) != 2 or len(val_classes) != 2:

            raise ValueError(
                f"Fold {fold} does not contain both classes."
            )

        # ----------------------------------------------------
        # DISPLAY SUBJECT-LEVEL DISTRIBUTION
        # ----------------------------------------------------

        train_subject_labels = subject_table[
            subject_table["subject"].isin(train_subjects)
        ]

        val_subject_labels = subject_table[
            subject_table["subject"].isin(val_subjects)
        ]

        print(f"\nFold {fold}")

        print(
            "Training class subjects:",
            train_subject_labels["label"]
            .value_counts()
            .sort_index()
            .to_dict()
        )

        print(
            "Validation class subjects:",
            val_subject_labels["label"]
            .value_counts()
            .sort_index()
            .to_dict()
        )

        # Recording-level distributions

        print(
            "Training recordings:",
            pd.Series(y_train[train_idx])
            .value_counts()
            .sort_index()
            .to_dict()
        )

        print(
            "Validation recordings:",
            pd.Series(y_train[val_idx])
            .value_counts()
            .sort_index()
            .to_dict()
        )

        print(
            f"Training subjects: {len(train_subject_set)}, "
            f"Validation subjects: {len(val_subject_set)}"
        )

        cv_splits.append((train_idx, val_idx))

    print("\nAll five subject-level CV folds passed validation.")

    return cv_splits


# ============================================================
# MODELS
# ============================================================

def get_models():

    return {

        "Logistic Regression": LogisticRegression(
            random_state=42,
            max_iter=3000,
            class_weight="balanced"
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=42,
            class_weight="balanced"
        ),

        "Random Forest": RandomForestClassifier(
            random_state=42,
            class_weight="balanced",
            n_jobs=1
        ),

        "SVM": SVC(
            random_state=42,
            probability=True,
            class_weight="balanced"
        ),

        "KNN": KNeighborsClassifier(),

        "Naive Bayes": GaussianNB(),

        "XGBoost": XGBClassifier(
            random_state=42,
            eval_metric="logloss",
            n_jobs=1
        ),

        "LightGBM": LGBMClassifier(
            random_state=42,
            verbose=-1,
            class_weight="balanced",
            n_jobs=1
        )
    }


# ============================================================
# HYPERPARAMETER GRIDS
# ============================================================

def get_param_grids():

    return {

        "Logistic Regression": {

            "classifier__C": [
                0.01, 0.1, 1, 10, 100
            ],

            "classifier__solver": [
                "liblinear",
                "lbfgs"
            ]
        },

        "Decision Tree": {

            "classifier__max_depth": [
                3, 5, 7, 10, None
            ],

            "classifier__min_samples_split": [
                2, 5, 10
            ],

            "classifier__min_samples_leaf": [
                1, 2, 4
            ]
        },

        "Random Forest": {

            "classifier__n_estimators": [
                50, 100, 200
            ],

            "classifier__max_depth": [
                3, 5, 7, 10, None
            ],

            "classifier__min_samples_split": [
                2, 5
            ],

            "classifier__min_samples_leaf": [
                1, 2, 4
            ]
        },

        "SVM": {

            "classifier__C": [
                0.01, 0.1, 1, 10, 100
            ],

            "classifier__kernel": [
                "linear", "rbf"
            ],

            "classifier__gamma": [
                "scale", "auto"
            ]
        },

        "KNN": {

            "classifier__n_neighbors": [
                3, 5, 7, 9, 11
            ],

            "classifier__weights": [
                "uniform", "distance"
            ]
        },

        "Naive Bayes": {

            "classifier__var_smoothing": [
                1e-12,
                1e-11,
                1e-10,
                1e-9,
                1e-8,
                1e-7
            ]
        },

        "XGBoost": {

            "classifier__n_estimators": [
                50, 100, 200
            ],

            "classifier__max_depth": [
                2, 3, 5
            ],

            "classifier__learning_rate": [
                0.01, 0.1, 0.3
            ],

            "classifier__subsample": [
                0.8, 1.0
            ]
        },

        "LightGBM": {

            "classifier__n_estimators": [
                50, 100, 200
            ],

            "classifier__max_depth": [
                3, 5, 7, -1
            ],

            "classifier__learning_rate": [
                0.01, 0.1, 0.3
            ],

            "classifier__num_leaves": [
                7, 15, 31
            ]
        }
    }


# ============================================================
# TRAIN AND TUNE ONE MODEL
# ============================================================

def train_model(
    X_train,
    y_train,
    model_name,
    model,
    cv_splits
):

    print(f"\nTraining {model_name}...")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", model)
    ])

    param_grid = get_param_grids()[model_name]

    grid_search = GridSearchCV(

        estimator=pipeline,

        param_grid=param_grid,

        cv=cv_splits,

        scoring="f1_macro",

        n_jobs=-1,

        return_train_score=False,

        refit=True,

        error_score="raise",

        verbose=0
    )

    grid_search.fit(
        X_train,
        y_train
    )

    print(
        "Best parameters:",
        grid_search.best_params_
    )

    print(
        f"Mean CV F1-macro: "
        f"{grid_search.best_score_:.4f}"
    )

    best_index = grid_search.best_index_

    cv_std = grid_search.cv_results_[
        "std_test_score"
    ][best_index]

    print(
        f"CV F1-macro standard deviation: "
        f"{cv_std:.4f}"
    )

    return (
        grid_search.best_estimator_,
        grid_search.best_score_,
        cv_std,
        grid_search.best_params_
    )


# ============================================================
# EVALUATE SELECTED MODEL ON TEST DATA
# ============================================================

def evaluate_selected_model(
    model,
    X_test,
    y_test,
    model_name
):

    print("\n" + "=" * 60)
    print("FINAL TEST SET EVALUATION")
    print("=" * 60)

    print(f"Selected model: {model_name}")

    predictions = model.predict(X_test)

    # --------------------------------------------------------
    # PROBABILITY OR DECISION SCORES FOR ROC-AUC
    # --------------------------------------------------------

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(X_test)

        positive_class_index = list(
            model.classes_
        ).index(1)

        y_score = probabilities[:, positive_class_index]

    elif hasattr(model, "decision_function"):

        y_score = model.decision_function(X_test)

    else:

        y_score = None

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    print("\nConfusion Matrix:")
    print(cm)

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Class 0", "Class 1"],
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    macro_precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    class_0_recall = recall_score(
        y_test,
        predictions,
        labels=[0],
        average=None,
        zero_division=0
    )[0]

    class_1_recall = recall_score(
        y_test,
        predictions,
        labels=[1],
        average=None,
        zero_division=0
    )[0]

    balanced_acc = balanced_accuracy_score(
        y_test,
        predictions
    )

    if y_score is not None and len(np.unique(y_test)) == 2:

        roc_auc = roc_auc_score(
            y_test,
            y_score
        )

    else:

        roc_auc = np.nan

    print("\nFinal Metrics:")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro Precision: {macro_precision:.4f}")
    print(f"Macro Recall: {macro_recall:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Class 0 Recall: {class_0_recall:.4f}")
    print(f"Class 1 Recall: {class_1_recall:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")

    return pd.DataFrame([{

        "Model": model_name,

        "Accuracy": accuracy,

        "Macro-Precision": macro_precision,

        "Macro-Recall": macro_recall,

        "Macro-F1": macro_f1,

        "Class-0-Recall": class_0_recall,

        "Class-1-Recall": class_1_recall,

        "Balanced-Accuracy": balanced_acc,

        "ROC-AUC": roc_auc

    }])


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def train_all_models():

    print("=" * 60)
    print("PARKINSON'S DISEASE ML TRAINING")
    print("SUBJECT-LEVEL STRATIFIED CROSS-VALIDATION")
    print("=" * 60)

    print("\nIMPORTANT:")
    print("Test data is not used for model selection.")
    print("Subjects are stratified before their recordings are assigned.")
    print("No subject can appear in both sides of a CV fold.")
    print("Scaling is performed inside each model pipeline.")
    print("Model selection uses training CV macro F1.")

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    (
        X_train,
        X_test,
        y_train,
        y_test,
        subject_train,
        subject_test
    ) = load_processed_data()

    # --------------------------------------------------------
    # CHECK TRAIN / TEST SUBJECT SEPARATION
    # --------------------------------------------------------

    if set(subject_train).intersection(set(subject_test)):

        raise ValueError(
            "Subject leakage detected between training and test sets."
        )

    print("\nTrain/test subject separation check passed.")

    # --------------------------------------------------------
    # CREATE CV SPLITS
    # --------------------------------------------------------

    cv_splits = create_cv_splits(
        X_train,
        y_train,
        subject_train
    )

    # --------------------------------------------------------
    # TRAIN MODELS
    # --------------------------------------------------------

    models = get_models()

    trained_models = {}

    results = []

    print("\n" + "=" * 60)
    print("HYPERPARAMETER TUNING")
    print("=" * 60)

    for name, model in models.items():

        try:

            (
                trained_model,
                cv_f1,
                cv_std,
                best_params
            ) = train_model(
                X_train,
                y_train,
                name,
                model,
                cv_splits
            )

            trained_models[name] = trained_model

            results.append({

                "Model": name,

                "CV_F1_Macro": cv_f1,

                "CV_F1_Std": cv_std,

                "Best_Params": str(best_params)

            })

        except Exception as error:

            print(
                f"\nERROR training {name}: {error}"
            )

    # --------------------------------------------------------
    # CHECK RESULTS
    # --------------------------------------------------------

    if not results:

        raise RuntimeError(
            "All models failed during training."
        )

    # --------------------------------------------------------
    # SELECT MODEL USING CV ONLY
    # --------------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="CV_F1_Macro",
        ascending=False
    ).reset_index(drop=True)

    best_model_name = results_df.iloc[0]["Model"]

    best_model = trained_models[best_model_name]

    print("\n" + "=" * 60)
    print("MODEL SELECTION USING CROSS-VALIDATION")
    print("=" * 60)

    print(
        results_df[
            ["Model", "CV_F1_Macro", "CV_F1_Std"]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print(
        f"\nSELECTED MODEL: {best_model_name}"
    )

    print(
        f"Selected CV Macro F1: "
        f"{results_df.iloc[0]['CV_F1_Macro']:.4f}"
    )

    # --------------------------------------------------------
    # SAVE SELECTED MODEL
    # --------------------------------------------------------

    joblib.dump(
        best_model,
        "models/best_model.pkl"
    )

    print("\nSelected model saved:")
    print("models/best_model.pkl")

    # --------------------------------------------------------
    # SAVE CV RESULTS
    # --------------------------------------------------------

    results_df.to_csv(
        "models/cv_model_results.csv",
        index=False
    )

    print("\nCV results saved:")
    print("models/cv_model_results.csv")

    # --------------------------------------------------------
    # FINAL TEST EVALUATION
    # Only the selected model is evaluated here.
    # --------------------------------------------------------

    test_results_df = evaluate_selected_model(
        best_model,
        X_test,
        y_test,
        best_model_name
    )

    test_results_df.to_csv(
        "models/model_results.csv",
        index=False
    )

    print("\nFinal test results saved:")
    print("models/model_results.csv")

    print("\n" + "=" * 60)
    print("MODEL TRAINING COMPLETE")
    print("=" * 60)

    return (
        best_model,
        results_df,
        test_results_df
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    train_all_models()
