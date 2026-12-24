
"""
Parkinson's Disease Classification
Explainable Machine Learning for Voice Biomarker Analysis

Research-oriented Streamlit application.

Author: Gul Jan
Date: August 2026
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA = os.path.join(DATA_DIR, "raw", "parkinsons.csv")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Parkinson's AI Research",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PROFESSIONAL COLOR THEME
# ============================================================

NAVY = "#123B5D"
DARK_NAVY = "#0B263D"
TEAL = "#1F7A8C"
LIGHT_TEAL = "#4A9BAA"
PALE_TEAL = "#EAF6F7"
GREEN = "#2E8B57"
RED = "#C94C4C"
GOLD = "#D89B35"
TEXT = "#203040"
MUTED = "#5B6B7A"
WHITE = "#FFFFFF"
LIGHT_BG = "#F6F9FB"
BORDER = "#D9E4EA"


# ============================================================
# EXACT UCI PARKINSON'S FEATURE ORDER
# ============================================================

FEATURE_NAMES = [
    "MDVP:Fo(Hz)",
    "MDVP:Fhi(Hz)",
    "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)",
    "MDVP:Jitter(Abs)",
    "MDVP:RAP",
    "MDVP:PPQ",
    "Jitter:DDP",
    "MDVP:Shimmer",
    "MDVP:Shimmer(dB)",
    "Shimmer:APQ3",
    "Shimmer:APQ5",
    "MDVP:APQ",
    "Shimmer:DDA",
    "NHR",
    "HNR",
    "RPDE",
    "DFA",
    "spread1",
    "spread2",
    "D2",
    "PPE"
]


# ============================================================
# EVALUATION METRIC COLUMNS
# ============================================================

METRIC_COLUMNS = [
    "Accuracy",
    "Macro-Precision",
    "Macro-Recall",
    "Macro-F1",
    "Class-0-Recall",
    "Class-1-Recall",
    "Balanced-Accuracy",
    "ROC-AUC"
]


# ============================================================
# CSS - PROFESSIONAL LIGHT THEME
# ============================================================

st.markdown(
    f"""
<style>

    /* =========================================
       MAIN APPLICATION
    ========================================= */

    .stApp {{
        background-color: {LIGHT_BG};
        color: {TEXT};
    }}

    .main .block-container {{
        padding-top: 2rem;
        padding-bottom: 3rem;
        padding-left: 2rem;
        padding-right: 2rem;
        max-width: 1450px;
    }}

    h1, h2, h3, h4 {{
        color: {NAVY} !important;
    }}

    p, li {{
        color: {TEXT};
        line-height: 1.65;
    }}

    .page-subtitle {{
        color: {MUTED} !important;
        font-size: 16px;
        margin-top: -10px;
        margin-bottom: 25px;
    }}

    /* =========================================
       SIDEBAR
    ========================================= */

    section[data-testid="stSidebar"] {{
        background-color: {DARK_NAVY};
        border-right: 1px solid #173E58;
        min-width: 15rem !important;
        max-width: 15rem !important;
    }}

    section[data-testid="stSidebar"] > div {{
        width: 15rem !important;
    }}

    section[data-testid="stSidebar"] * {{
        color: #FFFFFF !important;
    }}

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {{
        color: #FFFFFF !important;
    }}

    section[data-testid="stSidebar"] .stCaption {{
        color: #9FD7DE !important;
    }}

    section[data-testid="stSidebar"] div[role="radiogroup"] label {{
        color: #FFFFFF !important;
        background-color: transparent !important;
        border-radius: 8px;
    }}

    section[data-testid="stSidebar"] div[role="radiogroup"] label p {{
        color: #FFFFFF !important;
    }}

    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
        background-color: rgba(31,122,140,0.25) !important;
    }}

    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover p {{
        color: #8ED8E2 !important;
    }}

    /* =========================================
       RESEARCH AND METRIC CARDS
    ========================================= */

    .research-card {{
        background-color: {WHITE};
        border: 1px solid {BORDER};
        border-radius: 12px;
        padding: 22px;
        margin-bottom: 15px;
        box-shadow: 0 2px 8px rgba(18,59,93,0.05);
        color: {TEXT} !important;
    }}

    .metric-card {{
        background-color: {WHITE};
        border: 1px solid {BORDER};
        border-top: 4px solid {TEAL};
        border-radius: 10px;
        padding: 18px;
        text-align: center;
        min-height: 115px;
        color: {TEXT} !important;
    }}

    .metric-number {{
        color: {NAVY} !important;
        font-size: 28px;
        font-weight: 700;
    }}

    .metric-label {{
        color: {MUTED} !important;
        font-size: 14px;
        margin-top: 5px;
    }}

    /* =========================================
       STREAMLIT METRICS
    ========================================= */

    [data-testid="stMetric"] {{
        background-color: #FFFFFF !important;
        border: 1px solid {BORDER} !important;
        border-top: 4px solid {TEAL} !important;
        border-radius: 10px !important;
        padding: 16px !important;
        min-height: 110px;
    }}

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] *,
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] * {{
        opacity: 1 !important;
    }}

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {{
        color: {MUTED} !important;
    }}

    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] * {{
        color: {NAVY} !important;
        font-weight: 700 !important;
    }}

    /* =========================================
       INPUTS - WHITE BACKGROUND AND DARK TEXT
    ========================================= */

    .stNumberInput input,
    .stTextInput input {{
        background-color: #FFFFFF !important;
        color: #203040 !important;
        -webkit-text-fill-color: #203040 !important;
        opacity: 1 !important;
        border-color: #C9D7E0 !important;
    }}

    .stNumberInput label,
    .stTextInput label,
    .stSelectbox label {{
        color: #123B5D !important;
        font-weight: 600 !important;
    }}

    .stNumberInput button {{
        color: #123B5D !important;
    }}

    div[data-baseweb="input"] {{
        background-color: #FFFFFF !important;
        border-radius: 7px;
    }}

    div[data-baseweb="input"] input {{
        color: #203040 !important;
        -webkit-text-fill-color: #203040 !important;
    }}

    /* =========================================
       MESSAGE BOXES
    ========================================= */

    .success-box {{
        background-color: #EAF6EE !important;
        border: 1px solid #B9DCC5 !important;
        border-left: 5px solid {GREEN} !important;
        padding: 16px;
        border-radius: 8px;
        color: #245B3A !important;
        margin: 15px 0;
    }}

    .success-box * {{
        color: #245B3A !important;
    }}

    .warning-box {{
        background-color: #FFF8E8 !important;
        border: 1px solid #EAD7A7 !important;
        border-left: 5px solid {GOLD} !important;
        padding: 16px;
        border-radius: 8px;
        color: #634A19 !important;
        margin: 15px 0;
    }}

    .warning-box * {{
        color: #634A19 !important;
    }}

    .danger-box {{
        background-color: #FFF0F0 !important;
        border: 1px solid #E9BABA !important;
        border-left: 5px solid {RED} !important;
        padding: 16px;
        border-radius: 8px;
        color: #762626 !important;
        margin: 15px 0;
    }}

    .danger-box * {{
        color: #762626 !important;
    }}

    .info-box {{
        background-color: #EAF6F8 !important;
        border: 1px solid #B9DCE2 !important;
        border-left: 5px solid {TEAL} !important;
        padding: 16px;
        border-radius: 8px;
        color: #204D58 !important;
        margin: 15px 0;
    }}

    .info-box * {{
        color: #204D58 !important;
    }}

    /* =========================================
       RESEARCH INTERPRETATION
    ========================================= */

    .research-interpretation {{
        background-color: #FFF5E8 !important;
        border: 1px solid #E8C58B !important;
        border-left: 5px solid #C58A28 !important;
        border-radius: 9px;
        padding: 18px 20px;
        margin: 15px 0;
        color: #493719 !important;
        line-height: 1.65;
    }}

    .research-interpretation h4 {{
        color: #704B12 !important;
        margin-top: 0;
    }}

    .research-interpretation p,
    .research-interpretation strong {{
        color: #493719 !important;
    }}

    /* =========================================
       BUTTONS
    ========================================= */

    .stButton > button {{
        background-color: {TEAL};
        color: #FFFFFF !important;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.4rem;
        font-weight: 600;
    }}

    .stButton > button:hover {{
        background-color: {NAVY};
        color: #FFFFFF !important;
        border: none;
    }}

    /* =========================================
       TABLES
    ========================================= */

    [data-testid="stDataFrame"] {{
        border: 1px solid {BORDER};
        border-radius: 8px;
    }}

    /* =========================================
       FOOTER
    ========================================= */

    .footer {{
        margin-top: 50px;
        padding-top: 20px;
        border-top: 1px solid {BORDER};
        text-align: center;
        color: {MUTED};
        font-size: 13px;
    }}

</style>
""",
    unsafe_allow_html=True
)


# ============================================================
# LOAD DATA / MODEL
# ============================================================

@st.cache_data
def load_raw_dataset():

    if not os.path.exists(RAW_DATA):
        return None

    try:
        return pd.read_csv(RAW_DATA)
    except Exception:
        return None


@st.cache_resource
def load_best_model():

    path = os.path.join(MODEL_DIR, "best_model.pkl")

    if not os.path.exists(path):
        return None

    try:
        return joblib.load(path)
    except Exception:
        return None


@st.cache_data
def load_model_results():

    path = os.path.join(MODEL_DIR, "model_results.csv")

    if not os.path.exists(path):
        return None

    try:

        df = pd.read_csv(path)

        if "Model" not in df.columns:
            return None

        for col in METRIC_COLUMNS:

            if col in df.columns:
                df[col] = pd.to_numeric(
                    df[col],
                    errors="coerce"
                )

        return df

    except Exception:
        return None


# ============================================================
# MODEL HELPERS
# ============================================================

def get_final_classifier(model):

    if hasattr(model, "named_steps"):

        steps = list(model.named_steps.values())

        if steps:
            return steps[-1]

    return model


def normalize_metric(value):

    if pd.isna(value):
        return np.nan

    value = float(value)

    if 1 < value <= 100:
        value /= 100

    if 0 <= value <= 1:
        return value

    return np.nan


def get_class_recall_value(value):

    return normalize_metric(value)


def format_percentage(value):

    normalized = normalize_metric(value)

    if pd.isna(normalized):
        return "N/A"

    return f"{normalized:.2%}"


def get_subject_ids(df):

    if "name" not in df.columns:
        return None

    return (
        df["name"]
        .astype(str)
        .str.extract(r"S(\d+)", expand=False)
    )


# ============================================================
# DATASET INFORMATION
# ============================================================

def get_dataset_stats(df):

    if df is None:
        return None

    working = df.copy()

    if "subject_id" not in working.columns:

        extracted_ids = get_subject_ids(working)

        if extracted_ids is not None:
            working["subject_id"] = extracted_ids

    return {

        "recordings": len(working),

        "subjects": (
            working["subject_id"].nunique()
            if "subject_id" in working.columns
            else None
        ),

        "features": len([
            c for c in working.columns
            if c not in ["name", "status", "subject_id"]
        ]),

        "parkinson": int(
            (working["status"] == 1).sum()
        ) if "status" in working.columns else 0,

        "healthy": int(
            (working["status"] == 0).sum()
        ) if "status" in working.columns else 0
    }


# ============================================================
# SIDEBAR
# ============================================================

def render_sidebar():

    with st.sidebar:

        st.markdown(
            "<div style='text-align:center; font-size:42px;'>🧠</div>",
            unsafe_allow_html=True
        )

        st.markdown("## Parkinson's AI")

        st.caption("Explainable ML Research")

        st.markdown("---")
        st.markdown("**NAVIGATION**")

        page = st.radio(
            "Navigation",
            [
                "Prediction",
                "Data Exploration",
                "Model Comparison",
                "Explainable AI",
                "Experiments",
                "Research",
                "About"
            ],
            label_visibility="collapsed"
        )

        st.markdown("---")

        st.markdown(
            """
            **Research Prototype**

            Subject-aware evaluation

            Subject-level cross-validation

            Hyperparameter tuning

            SHAP explainability
            """
        )

        st.markdown("---")

        st.caption("Academic research only")

    return page


# ============================================================
# PAGE HEADER
# ============================================================

def page_header(title, subtitle):

    st.markdown(f"# {title}")

    st.markdown(
        f'<div class="page-subtitle">{subtitle}</div>',
        unsafe_allow_html=True
    )


# ============================================================
# PREDICTION PAGE
# ============================================================

def page_prediction():

    page_header(
        "Parkinson's Disease Prediction",
        "Research prototype for voice-biomarker classification"
    )

    model = load_best_model()
    df = load_raw_dataset()

    if model is None:

        st.error(
            "The trained model was not found or could not be loaded. "
            "Please run the model training script first."
        )

        return

    if df is None:

        st.error(
            "The Parkinson's dataset was not found at "
            "`data/raw/parkinsons.csv`."
        )

        return

    stats = get_dataset_stats(df)

    classifier = get_final_classifier(model)
    model_name = type(classifier).__name__

    st.markdown(
        f"""
        <div class="info-box">
            <b>Current trained model:</b> {model_name}<br>
            The saved model pipeline handles its required
            preprocessing before generating predictions.
        </div>
        """,
        unsafe_allow_html=True
    )

    # Dataset metrics

    if stats:

        c1, c2, c3, c4 = st.columns(4)

        metrics = [
            (stats["recordings"], "Voice recordings"),
            (
                stats["subjects"]
                if stats["subjects"] is not None else "N/A",
                "Independent subjects"
            ),
            (stats["features"], "Voice features"),
            ("SHAP", "Explainability")
        ]

        for col, (value, label) in zip(
            [c1, c2, c3, c4],
            metrics
        ):

            with col:

                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-number">{value}</div>
                        <div class="metric-label">{label}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    # Input validation

    st.markdown("### Voice Biomarker Input")

    st.markdown(
        """
        Enter values for the 22 voice biomarkers used by the UCI dataset.
        These values are intended for research experimentation only.
        """
    )

    missing_features = [
        feature for feature in FEATURE_NAMES
        if feature not in df.columns
    ]

    if missing_features:

        st.error(
            "The dataset is missing expected UCI features: "
            + ", ".join(missing_features)
        )

        return

    if "status" not in df.columns:

        st.error(
            "The dataset does not contain the target column 'status'."
        )

        return

    col1, col2 = st.columns(2)

    input_values = {}
    midpoint = len(FEATURE_NAMES) // 2

    with col1:

        for feature in FEATURE_NAMES[:midpoint]:

            series = pd.to_numeric(
                df[feature],
                errors="coerce"
            ).dropna()

            if series.empty:

                st.error(f"No valid values found for {feature}.")
                return

            min_value = float(series.min())
            max_value = float(series.max())
            default_value = float(series.median())

            input_values[feature] = st.number_input(
                feature,
                min_value=min_value,
                max_value=max_value,
                value=default_value,
                format="%.6f",
                key=f"input_{feature}",
                help=(
                    f"Dataset range: "
                    f"{min_value:.6f} – {max_value:.6f}"
                )
            )

    with col2:

        for feature in FEATURE_NAMES[midpoint:]:

            series = pd.to_numeric(
                df[feature],
                errors="coerce"
            ).dropna()

            if series.empty:

                st.error(f"No valid values found for {feature}.")
                return

            min_value = float(series.min())
            max_value = float(series.max())
            default_value = float(series.median())

            input_values[feature] = st.number_input(
                feature,
                min_value=min_value,
                max_value=max_value,
                value=default_value,
                format="%.6f",
                key=f"input_{feature}",
                help=(
                    f"Dataset range: "
                    f"{min_value:.6f} – {max_value:.6f}"
                )
            )

    st.markdown("---")

    predict_col, reset_col = st.columns([3, 1])

    with predict_col:

        predict_button = st.button(
            "🔬 Predict",
            width="stretch"
        )

    with reset_col:

        if st.button(
            "Reset",
            width="stretch"
        ):

            st.rerun()

    # Prediction

    if predict_button:

        try:

            input_df = pd.DataFrame(
                [[
                    input_values[feature]
                    for feature in FEATURE_NAMES
                ]],
                columns=FEATURE_NAMES
            )

            prediction = model.predict(input_df)[0]

            decision_score = None

            if hasattr(model, "decision_function"):

                try:

                    decision_score = float(
                        np.asarray(
                            model.decision_function(input_df)
                        ).ravel()[0]
                    )

                except Exception:

                    decision_score = None

            st.markdown("### Prediction Result")

            if prediction == 1:

                st.markdown(
                    """
                    <div class="danger-box">
                        <h3>Model Output: Parkinson's Class</h3>
                        The model classified this input as belonging
                        to the Parkinson's class.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    """
                    <div class="success-box">
                        <h3>Model Output: Healthy Class</h3>
                        The model classified this input as belonging
                        to the healthy class.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            if decision_score is not None:

                st.metric(
                    "Model decision score",
                    f"{decision_score:.4f}"
                )

                st.markdown(
                    """
                    <div class="info-box">
                        <b>Interpretation:</b>
                        This is the model's decision-function score,
                        not a probability. Its interpretation depends
                        on the classifier and its decision boundary.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.markdown(
                """
                <div class="warning-box">
                    <b>Important:</b> This is a machine-learning
                    research output, not a medical diagnosis.
                    The model has not been clinically validated and
                    must not be used for diagnosis, treatment,
                    screening, or patient risk assessment.
                </div>
                """,
                unsafe_allow_html=True
            )

        except Exception as e:

            st.error("Prediction could not be completed.")
            st.exception(e)


# ============================================================
# DATA EXPLORATION PAGE
# ============================================================

def page_data_exploration():

    page_header(
        "Data Exploration",
        "Understanding the UCI Parkinson's voice-biomarker dataset"
    )

    df = load_raw_dataset()

    if df is None:

        st.error("Dataset not found.")
        return

    stats = get_dataset_stats(df)

    st.markdown("### Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        (stats["recordings"], "Total recordings"),
        (
            stats["subjects"]
            if stats["subjects"] is not None else "N/A",
            "Independent subjects"
        ),
        (stats["features"], "Voice features"),
        (
            df["status"].nunique()
            if "status" in df.columns else "N/A",
            "Classes"
        )
    ]

    for col, (value, label) in zip(
        [c1, c2, c3, c4],
        metrics
    ):

        with col:

            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-number">
                        {value}
                    </div>
                    <div class="metric-label">
                        {label}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    # Class distribution

    st.markdown("### Class Distribution")

    if "status" not in df.columns:

        st.error("The target column 'status' is missing.")
        return

    class_counts = df["status"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(7, 4))

    labels = ["Healthy", "Parkinson's"]

    values = [
        class_counts.get(0, 0),
        class_counts.get(1, 0)
    ]

    bars = ax.bar(
        labels,
        values,
        color=[GREEN, RED],
        width=0.55
    )

    ax.set_ylabel("Number of recordings")
    ax.set_title("Recording-Level Class Distribution")
    ax.grid(axis="y", alpha=0.2)

    for bar, value in zip(bars, values):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 2,
            str(value),
            ha="center",
            fontweight="bold"
        )

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    st.pyplot(fig, width="stretch")
    plt.close(fig)

    # Subject-level structure

    st.markdown("### Subject-Level Structure")

    st.markdown(
        """
        <div class="info-box">
            <b>Why subject-level splitting matters:</b><br>
            The dataset contains multiple recordings from the same person.
            Randomly splitting individual recordings can place recordings
            from one person into both training and test sets, producing
            overly optimistic results. Subject-aware splitting separates
            subjects rather than individual recordings.
        </div>
        """,
        unsafe_allow_html=True
    )

    subject_df = df.copy()

    if "subject_id" not in subject_df.columns:

        extracted_ids = get_subject_ids(subject_df)

        if extracted_ids is not None:
            subject_df["subject_id"] = extracted_ids

    if "subject_id" in subject_df.columns:

        subject_df = subject_df.dropna(
            subset=["subject_id"]
        )

        recordings = (
            subject_df.groupby("subject_id")
            .size()
            .reset_index(name="recordings")
        )

        if not recordings.empty:

            fig, ax = plt.subplots(figsize=(10, 4))

            ax.hist(
                recordings["recordings"],
                bins=np.arange(
                    recordings["recordings"].min() - 0.5,
                    recordings["recordings"].max() + 1.5,
                    1
                ),
                color=TEAL,
                edgecolor="white"
            )

            ax.set_xlabel("Recordings per subject")
            ax.set_ylabel("Number of subjects")
            ax.set_title("Recordings per Independent Subject")
            ax.grid(axis="y", alpha=0.2)

            fig.patch.set_facecolor("white")
            ax.set_facecolor("white")

            st.pyplot(fig, width="stretch")
            plt.close(fig)

    # Dataset preview

    st.markdown("### Dataset Preview")

    st.dataframe(
        df.head(10),
        width="stretch",
        hide_index=True
    )

    st.markdown("### Feature List")

    available_features = [
        c for c in FEATURE_NAMES
        if c in df.columns
    ]

    feature_table = pd.DataFrame({
        "Feature": available_features,
        "Data Type": [
            str(df[c].dtype)
            for c in available_features
        ]
    })

    st.dataframe(
        feature_table,
        width="stretch",
        hide_index=True
    )


# ============================================================
# MODEL COMPARISON
# ============================================================

def page_model_comparison():

    page_header(
        "Model Comparison",
        "Subject-aware evaluation of machine-learning algorithms"
    )

    results = load_model_results()

    if results is None:

        st.error(
            "Model results were not found or the results file "
            "does not contain a Model column. Run the training script first."
        )

        return

    if "Macro-F1" not in results.columns:

        st.error(
            "The model results file does not contain the required "
            "'Macro-F1' column. Please check the output of models.py."
        )

        st.write(
            "Available columns:",
            results.columns.tolist()
        )

        return

    results = results.dropna(
        subset=["Macro-F1"]
    ).copy()

    if results.empty:

        st.warning(
            "No valid Macro-F1 evaluation results are available."
        )

        return

    # Normalize metrics.

    for metric in METRIC_COLUMNS:

        if metric in results.columns:

            results[metric] = results[metric].apply(
                normalize_metric
            )

    st.markdown(
        """
        <div class="info-box">
            Models are evaluated using subject-aware data splitting.
            Subject-level cross-validation helps prevent recordings from
            the same subject appearing in both training and validation
            folds when implemented correctly in the training pipeline.
        </div>
        """,
        unsafe_allow_html=True
    )

    # --------------------------------------------------------
    # BEST MODEL
    # --------------------------------------------------------

    best_row = results.loc[
        results["Macro-F1"].idxmax()
    ]

    best_model_name = str(best_row["Model"])
    best_macro_f1 = best_row["Macro-F1"]

    balanced_accuracy = best_row.get(
        "Balanced-Accuracy",
        np.nan
    )

    cv_path = os.path.join(MODEL_DIR, "cv_model_results.csv")

    if os.path.exists(cv_path):

        cv_results = pd.read_csv(cv_path)

        st.markdown("### Cross-Validation: All Models")

        st.dataframe(
            cv_results,
            width="stretch",
            hide_index=True
        )

        st.bar_chart(
            cv_results.set_index("Model")["CV_F1_Macro"]
        )

        st.caption(
            "The final model was selected using these "
            "cross-validation scores. The results below are for "
            "that model on the hold-out test set."
        )

    st.markdown("### Selected Model: Hold-out Test")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(
            label="Selected Model",
            value=best_model_name
        )

    with c2:

        st.metric(
            label="Macro-F1",
            value=format_percentage(best_macro_f1)
        )

    with c3:

        st.metric(
            label="Balanced Accuracy",
            value=format_percentage(balanced_accuracy)
        )

    # --------------------------------------------------------
    # CLASS-SPECIFIC RECALL
    # --------------------------------------------------------

    class_0_recall = get_class_recall_value(
        best_row.get("Class-0-Recall", np.nan)
    )

    class_1_recall = get_class_recall_value(
        best_row.get("Class-1-Recall", np.nan)
    )

    # --------------------------------------------------------
    # PERFORMANCE WARNING
    # --------------------------------------------------------

    if (
        pd.notna(class_0_recall)
        and pd.notna(class_1_recall)
        and (
            class_0_recall < 0.5
            or class_1_recall < 0.5
        )
    ):

        st.markdown(
            """
            <div class="warning-box">
                <b>Class performance warning:</b>
                The selected model has recall below 50% for at least
                one class. This indicates that its predictions are
                not sufficiently balanced. The model should not be
                described as reliable based on its overall accuracy alone.
            </div>
            """,
            unsafe_allow_html=True
        )

    # --------------------------------------------------------
    # RESEARCH INTERPRETATION
    # --------------------------------------------------------

    if (
        pd.notna(class_0_recall)
        and pd.notna(class_1_recall)
    ):

        recall_difference = abs(
            class_0_recall - class_1_recall
        )

        if recall_difference >= 0.25:

            interpretation_title = (
                "Substantial difference in class recall"
            )

            interpretation_text = (
                "The current model demonstrates a substantial "
                "difference in recall between the two classes. "
                "It identifies one class more frequently than "
                "the other, indicating imbalanced class-specific "
                "performance. The model's performance must be "
                "interpreted cautiously and is not sufficient "
                "to establish reliable classification or "
                "clinical usefulness."
            )

        elif (
            class_0_recall < 0.5
            or class_1_recall < 0.5
        ):

            interpretation_title = (
                "Limited class-specific performance"
            )

            interpretation_text = (
                "The model has limited recall for at least one "
                "class. Both class-specific performance and the "
                "overall evaluation metrics should be considered "
                "before drawing conclusions."
            )

        else:

            interpretation_title = (
                "More balanced class recall"
            )

            interpretation_text = (
                "The two class-specific recall values do not show "
                "a large difference under the selected threshold. "
                "This does not establish clinical reliability. "
                "The results still require cautious interpretation "
                "and independent validation."
            )

        st.markdown(
            f"""
            <div class="research-interpretation">
                <h4>Research interpretation</h4>
                <p><b>{interpretation_title}</b></p>
                <p>{interpretation_text}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.info(
            "Class-specific recall values are unavailable. "
            "The research interpretation cannot be generated."
        )

    # --------------------------------------------------------
    # PERFORMANCE TABLE
    # --------------------------------------------------------

    st.markdown("### Performance Table")

    display_df = results.copy()

    available_metrics = [
        col for col in METRIC_COLUMNS
        if col in display_df.columns
    ]

    for col in available_metrics:

        display_df[col] = display_df[col].apply(
            format_percentage
        )

    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True
    )

    # --------------------------------------------------------
    # PERFORMANCE VISUALIZATION
    # --------------------------------------------------------

    st.markdown("### Performance Visualization")

    metrics = [
        "Accuracy",
        "Macro-Precision",
        "Macro-Recall",
        "Macro-F1",
        "Balanced-Accuracy"
    ]

    metrics = [
        metric for metric in metrics
        if metric in results.columns
        and results[metric].notna().any()
    ]

    if metrics:

        plot_df = results.copy()

        fig, ax = plt.subplots(figsize=(12, 6))

        x = np.arange(len(plot_df))
        width = 0.8 / len(metrics)

        colors = [
            NAVY,
            TEAL,
            LIGHT_TEAL,
            "#7BC0C9",
            GREEN
        ]

        for i, metric in enumerate(metrics):

            offsets = (
                i - (len(metrics) - 1) / 2
            ) * width

            ax.bar(
                x + offsets,
                plot_df[metric],
                width,
                label=metric,
                color=colors[i]
            )

        ax.set_xticks(x)

        ax.set_xticklabels(
            plot_df["Model"],
            rotation=20,
            ha="right"
        )

        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title("Subject-Aware Model Performance")
        ax.legend()
        ax.grid(axis="y", alpha=0.2)

        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        st.pyplot(
            fig,
            width="stretch"
        )

        plt.close(fig)

    else:

        st.info(
            "No performance metrics are available for visualization."
        )

    # --------------------------------------------------------
    # CLASS-SPECIFIC RECALL
    # --------------------------------------------------------

    recall_metrics = [
        "Class-0-Recall",
        "Class-1-Recall"
    ]

    available_recall_metrics = [
        metric for metric in recall_metrics
        if metric in results.columns
    ]

    if available_recall_metrics:

        st.markdown("### Class-Specific Recall")

        recall_df = results[
            ["Model"] + available_recall_metrics
        ].copy()

        recall_df = recall_df.rename(
            columns={
                "Class-0-Recall": "Healthy Class Recall",
                "Class-1-Recall": "Parkinson's Class Recall"
            }
        )

        for col in recall_df.columns:

            if col != "Model":

                recall_df[col] = recall_df[col].apply(
                    format_percentage
                )

        st.dataframe(
            recall_df,
            width="stretch",
            hide_index=True
        )

    # --------------------------------------------------------
    # EVALUATION METRICS
    # --------------------------------------------------------

    st.markdown("### Evaluation Metrics")

    st.markdown(
        """
        **Accuracy:** Overall proportion of correct predictions.

        **Macro-Precision:** Average precision across both classes,
        giving each class equal weight.

        **Macro-Recall:** Average recall across both classes,
        giving each class equal weight.

        **Macro-F1:** Average F1-score across both classes.
        This is the primary model-selection metric.

        **Class-0 Recall:** Proportion of healthy-class recordings
        correctly classified.

        **Class-1 Recall:** Proportion of Parkinson's-class recordings
        correctly classified.

        **Balanced Accuracy:** Average recall across both classes.

        **ROC-AUC:** Measures the model's ability to distinguish
        between classes across classification thresholds.
        """
    )


# ============================================================
# EXPLAINABLE AI
# ============================================================

def page_explainable_ai():

    page_header(
        "Explainable AI",
        "Understanding which voice biomarkers influence model predictions"
    )

    st.markdown(
        """
        <div class="info-box">
            This project uses <b>SHAP (SHapley Additive exPlanations)</b>
            to investigate model behavior and feature importance.
            Explainability helps researchers understand which voice
            biomarkers contribute most strongly to model predictions.
        </div>
        """,
        unsafe_allow_html=True
    )

    shap_global = os.path.join(
        FIGURES_DIR,
        "shap_global_importance.png"
    )

    shap_summary = os.path.join(
        FIGURES_DIR,
        "shap_summary_plot.png"
    )

    shap_waterfall = os.path.join(
        FIGURES_DIR,
        "shap_waterfall.png"
    )

    if os.path.exists(shap_global):

        st.markdown("### Global Feature Importance")

        st.image(
            shap_global,
            width="stretch"
        )

    else:

        st.warning(
            "Global SHAP figure not found. "
            "Run the explainability script first."
        )

    if os.path.exists(shap_summary):

        st.markdown("### SHAP Summary Plot")

        st.image(
            shap_summary,
            width="stretch"
        )

    if os.path.exists(shap_waterfall):

        st.markdown("### Individual Prediction Explanation")

        st.image(
            shap_waterfall,
            width="stretch"
        )

    st.markdown("### How to Interpret SHAP")

    st.markdown(
        """
        SHAP values estimate how individual features contribute to a
        model output.

        - **Positive SHAP contribution:** pushes the model toward the
          explained output class.
        - **Negative SHAP contribution:** pushes the model away from
          the explained output class.
        - **Larger absolute SHAP value:** stronger influence on the
          prediction.

        These explanations describe model behavior, not biological
        or clinical causation.
        """
    )

    st.markdown(
        """
        <div class="warning-box">
            <b>Important scientific distinction:</b>
            Feature importance does not prove that a voice feature causes
            Parkinson's disease. SHAP explains associations learned by
            the machine-learning model.
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# EXPERIMENTS
# ============================================================

def page_experiments():

    page_header(
        "Experiments",
        "Evaluation methodology and reproducibility"
    )

    st.markdown("### Experimental Design")

    results = load_model_results()

    selected_model = "Not available"

    if (
        results is not None
        and "Macro-F1" in results.columns
        and not results["Macro-F1"].dropna().empty
    ):

        normalized_f1 = results["Macro-F1"].apply(
            normalize_metric
        )

        if normalized_f1.notna().any():

            best_index = normalized_f1.idxmax()

            selected_model = results.loc[
                best_index,
                "Model"
            ]

    experiment_data = [
        ["Dataset", "UCI Parkinson's Disease Dataset"],
        ["Recordings", "195"],
        ["Independent subjects", "32"],
        ["Features", "22 voice biomarkers"],
        ["Train/Test Strategy", "Subject-aware holdout split"],
        ["Cross-validation", "Subject-level stratified cross-validation"],
        ["Hyperparameter tuning", "As implemented in the training script"],
        ["Preprocessing", "As saved in the trained model pipeline"],
        ["Selected model", str(selected_model)],
        ["Primary selection metric", "Macro-F1"],
        ["Explainability", "SHAP"]
    ]

    experiment_df = pd.DataFrame(
        experiment_data,
        columns=["Component", "Method"]
    )

    st.dataframe(
        experiment_df,
        width="stretch",
        hide_index=True
    )

    st.markdown("### Subject-Level Leakage Prevention")

    st.markdown(
        """
        The original dataset contains repeated voice recordings for the
        same subjects.

        A conventional random sample split could place recordings from
        one subject in both training and test sets.

        This project uses subject-aware evaluation to keep recordings
        from the same individual together during data splitting and
        subject-level cross-validation.

        This approach is intended to reduce subject-level data leakage
        and provide a more meaningful evaluation on unseen subjects.
        """
    )

    # Subject overlap check

    try:

        train_subject_path = os.path.join(
            PROCESSED_DIR,
            "subject_train.csv"
        )

        test_subject_path = os.path.join(
            PROCESSED_DIR,
            "subject_test.csv"
        )

        if (
            os.path.exists(train_subject_path)
            and os.path.exists(test_subject_path)
        ):

            train_subjects = set(
                pd.read_csv(train_subject_path)
                .iloc[:, 0]
                .dropna()
            )

            test_subjects = set(
                pd.read_csv(test_subject_path)
                .iloc[:, 0]
                .dropna()
            )

            overlap = train_subjects.intersection(
                test_subjects
            )

            if len(overlap) == 0:

                st.markdown(
                    """
                    <div class="success-box">
                        <b>Subject leakage check passed</b><br>
                        No subject appears in both the training and test sets.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    f"""
                    <div class="danger-box">
                        <b>Subject overlap detected</b><br>
                        {len(overlap)} subject(s) appear in both sets.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        else:

            st.warning(
                "Subject split files were not found. "
                "The application could not independently verify "
                "the train/test subject separation."
            )

    except Exception as e:

        st.warning(
            f"Could not perform subject overlap check: {e}"
        )

    # Generated figures

    st.markdown("### Generated Evaluation Figures")

    figure_files = [
        ("Random vs Subject-wise Split", "leakage_comparison.png"),
        ("Model Comparison", "model_comparison.png"),
        ("Confusion Matrix", "confusion_matrix.png"),
        ("ROC Curve", "roc_curve.png"),
        ("Subject Distribution", "subject_distribution.png")
    ]

    for title, filename in figure_files:

        path = os.path.join(
            FIGURES_DIR,
            filename
        )

        if os.path.exists(path):

            st.markdown(f"#### {title}")

            st.image(
                path,
                width="stretch"
            )


# ============================================================
# RESEARCH PAGE
# ============================================================

def page_research():

    page_header(
        "Research Methodology",
        "Scientific design, evaluation strategy, and interpretation"
    )

    st.markdown("### Research Question")

    st.markdown(
        """
        **Can machine-learning models classify Parkinson's disease
        from voice biomarkers while maintaining subject-independent
        evaluation and interpretable model behavior?**
        """
    )

    # Research pipeline

    st.markdown("### Research Pipeline")

    pipeline = [
        (
            "01",
            "Dataset",
            "UCI Parkinson's voice recordings"
        ),
        (
            "02",
            "Subject Identification",
            "Identify independent subjects from recording identifiers"
        ),
        (
            "03",
            "Data Splitting",
            "Subject-aware training and test partition"
        ),
        (
            "04",
            "Model Selection",
            "Subject-level stratified cross-validation"
        ),
        (
            "05",
            "Optimization",
            "Hyperparameter tuning using training data"
        ),
        (
            "06",
            "Evaluation",
            "Accuracy, macro precision, macro recall, macro F1 and ROC-AUC"
        ),
        (
            "07",
            "Explainability",
            "SHAP-based analysis of model predictions"
        ),
        (
            "08",
            "Interpretation",
            "Analysis of performance, limitations and model behavior"
        )
    ]

    for number, title, description in pipeline:

        with st.container(border=True):

            col1, col2 = st.columns([0.12, 0.88])

            with col1:

                st.markdown(
                    f"""
                    <h3 style="
                        color:#167D8D;
                        margin:0;
                        font-size:20px;
                    ">{number}</h3>
                    """,
                    unsafe_allow_html=True
                )

            with col2:

                st.markdown(f"**{title}**")

                st.caption(description)

    # Scientific contribution

    st.markdown("### Scientific Contribution")

    st.markdown(
        """
        This project focuses on investigating how evaluation
        methodology affects reported machine-learning performance.

        The UCI Parkinson's dataset contains multiple recordings
        from some of the same individuals. A conventional random
        recording-level split can therefore place recordings
        from one subject in both training and test sets.

        Subject-aware evaluation keeps recordings from the same
        individual together during data splitting. This is intended
        to provide a more meaningful assessment of performance
        on subjects not used during model training.

        The project emphasizes **methodological rigor,
        transparent evaluation and explainability rather than
        maximizing a performance score**.
        """
    )

    # Limitations

    st.markdown("### Limitations")

    limitations = [
        "Small number of independent subjects (32).",
        "Multiple voice recordings belong to the same subjects.",
        "Results may depend on the characteristics of the UCI dataset.",
        "Limited demographic diversity in the dataset.",
        "No independent external clinical validation.",
        "Voice measurements can be influenced by factors unrelated to Parkinson's disease.",
        "The model is a research prototype and is not clinically validated."
    ]

    for limitation in limitations:

        st.markdown(f"- {limitation}")

    st.markdown(
        """
        <div class="info-box">
            <b>Scientific transparency</b><br><br>
            These limitations are documented to support reproducibility,
            responsible interpretation and a clear understanding
            of the scope of this research.
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# ABOUT PAGE
# ============================================================

def page_about():

    page_header(
        "About",
        "Project overview and technical context"
    )

    st.markdown(
        """
        <div class="research-card">
            <h3>What is this project?</h3>

            A research-oriented machine-learning project investigating
            Parkinson's disease classification from voice biomarkers
            using subject-aware evaluation and Explainable AI.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### Dataset")

    st.markdown(
        """
        **UCI Parkinson's Disease Dataset**

        - 195 voice recordings
        - 32 independent subjects
        - 22 voice biomarker features
        - Binary classification target
        """
    )

    st.markdown("### Machine Learning")

    st.markdown(
        """
        The project includes several candidate machine-learning
        algorithms for experimentation and evaluation:

        - Logistic Regression
        - Decision Tree
        - Random Forest
        - Support Vector Machine
        - K-Nearest Neighbors
        - Naive Bayes
        - XGBoost
        - LightGBM

        Hyperparameter optimization and model selection are performed
        using the subject-aware validation methodology implemented
        in the training script.
        """
    )

    st.markdown("### Explainability")

    st.markdown(
        """
        **SHAP (SHapley Additive exPlanations)** is used to investigate
        which features influence model predictions.
        """
    )

    st.markdown("### Technical Stack")

    tech = pd.DataFrame(
        {
            "Technology": [
                "Python",
                "Pandas / NumPy",
                "Scikit-learn",
                "XGBoost",
                "LightGBM",
                "SHAP",
                "Streamlit",
                "Matplotlib"
            ],

            "Purpose": [
                "Programming",
                "Data processing",
                "Machine learning",
                "Gradient boosting",
                "Gradient boosting",
                "Explainable AI",
                "Interactive research interface",
                "Visualization"
            ]
        }
    )

    st.dataframe(
        tech,
        width="stretch",
        hide_index=True
    )

    # Research disclaimer

    st.markdown("### Research Disclaimer")

    st.markdown(
        """
        <div class="danger-box">
            <h3>This model is a research prototype.</h3>

            <p>
                It is not clinically validated and must not be used
                for medical diagnosis, treatment decisions, clinical
                screening, or patient risk assessment.
            </p>

            <p>
                All predictions and explanations are research outputs
                and should be interpreted with caution.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# MAIN
# ============================================================

def main():

    selected_page = render_sidebar()

    pages = {

        "Prediction": page_prediction,

        "Data Exploration": page_data_exploration,

        "Model Comparison": page_model_comparison,

        "Explainable AI": page_explainable_ai,

        "Experiments": page_experiments,

        "Research": page_research,

        "About": page_about
    }

    page_function = pages.get(
        selected_page,
        page_prediction
    )

    page_function()

    # Footer

    st.markdown("---")

    st.markdown(
        "**Parkinson's AI Research Prototype**"
    )

    st.caption(
        "Built with Streamlit, Scikit-learn, SHAP, XGBoost and LightGBM"
    )

    st.caption(
        "Data source: UCI Machine Learning Repository — "
        "Parkinson's Disease Dataset"
    )

    st.caption(
        "Research prototype — Not clinically validated"
    )


if __name__ == "__main__":
    main()
