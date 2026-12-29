
import json
import warnings
from pathlib import Path

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

from pytorch_tabnet.tab_model import TabNetClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Hotel Cancellation Analytics",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 2. PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"

METADATA_PATH = ARTIFACTS / "metadata" / "feature_metadata.json"
FNN_PATH = ARTIFACTS / "models" / "fnn_model.keras"
TABNET_PATH = ARTIFACTS / "models" / "tabnet_model.zip"
PREPROCESSOR_PATH = ARTIFACTS / "preprocessors" / "preprocessor.joblib"

SHAP_DIR = ARTIFACTS / "shap"
FIGURE_DIR = RESULTS / "figures"
METRICS_PATH = RESULTS / "metrics" / "model_comparison_test.csv"

TARGET = "is_canceled"

# Kolom original yang tidak digunakan saat training.
IGNORED_COLUMNS = [
    "reservation_status",
    "reservation_status_date"
]

# ============================================================
# 3. CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>
    :root {
        color-scheme: light;
    }

    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background: #F5F6F8;
        color: #202633;
    }

    [data-testid="stMain"] .block-container {
        max-width: 1500px;
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }

    [data-testid="stMain"] p,
    [data-testid="stMain"] li,
    [data-testid="stMain"] label,
    [data-testid="stMain"] .stMarkdown,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] {
        color: #26313F !important;
        line-height: 1.7;
    }

    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] h4 {
        color: #4B1721 !important;
        line-height: 1.3;
        font-weight: 750 !important;
    }

    [data-testid="stMain"] li::marker {
        color: #681B2A !important;
        font-weight: 800;
    }

    [data-testid="stMain"] strong,
    [data-testid="stMain"] b {
        color: #35131B !important;
        font-weight: 800 !important;
    }

    [data-testid="stMain"] a {
        color: #7A2032 !important;
    }

    .main-header {
        background: linear-gradient(
            115deg,
            #3D1019 0%,
            #681B2A 58%,
            #8B3544 100%
        );
        padding: 30px 34px;
        border-radius: 16px;
        margin-bottom: 28px;
        box-shadow: 0 8px 22px rgba(62,16,25,0.12);
    }

    .main-header h1 {
        color: #FFFFFF !important;
        font-size: clamp(1.55rem, 2.5vw, 2rem);
        font-weight: 800 !important;
        margin: 0 0 10px 0;
    }

    .main-header p {
        color: #FFFFFF !important;
        font-weight: 700 !important;
        margin: 0;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(
            180deg,
            #641B29 0%,
            #3D1019 100%
        );
    }

    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #FFFFFF !important;
    }

    section[data-testid="stSidebar"] a {
        color: #FFDCE3 !important;
    }

    section[data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.25);
    }

    [data-testid="stMain"] input,
    [data-testid="stMain"] textarea,
    [data-testid="stMain"] [data-baseweb="select"] *,
    section[data-testid="stSidebar"] input,
    section[data-testid="stSidebar"] [data-baseweb="select"] * {
        color: #202633 !important;
    }

    [data-testid="stMain"] input,
    [data-testid="stMain"] textarea,
    [data-testid="stMain"] [data-baseweb="select"] > div {
        background-color: #FFFFFF;
    }

    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E1E4E9;
        border-radius: 13px;
        padding: 17px 19px;
        box-shadow: 0 2px 8px rgba(25,35,50,0.04);
    }

    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
        color: #596273 !important;
        font-weight: 700 !important;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #35131B !important;
        font-weight: 800 !important;
    }

    div[data-testid="stButton"] button,
    div[data-testid="stDownloadButton"] button,
    div[data-testid="stFormSubmitButton"] button {
        border-radius: 9px;
        min-height: 2.55rem;
        font-weight: 800 !important;
    }

    div[data-testid="stButton"] button[kind="primary"],
    div[data-testid="stFormSubmitButton"] button[kind="primary"] {
        background: #681B2A !important;
        border: 1px solid #681B2A !important;
        color: #FFFFFF !important;
        font-weight: 800 !important;
    }

    div[data-testid="stButton"] button[kind="primary"] *,
    div[data-testid="stFormSubmitButton"] button[kind="primary"] * {
        color: #FFFFFF !important;
        font-weight: 800 !important;
    }

    div[data-testid="stAlert"] {
        background: #243244 !important;
        border: 1px solid #34465B !important;
        border-radius: 11px;
    }

    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] span,
    div[data-testid="stAlert"] div,
    div[data-testid="stAlert"] strong {
        color: #FFFFFF !important;
        font-weight: 800 !important;
    }

    [data-testid="stExpander"] {
        background: #FFFFFF;
        border: 1px solid #D8DDE5;
        border-radius: 11px;
    }

    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary span {
        color: #26313F !important;
        font-weight: 700 !important;
    }

    div[data-testid="stDataFrame"],
    div[data-testid="stTable"] {
        border: 1px solid #E1E4E9;
        border-radius: 11px;
        overflow: hidden;
        background: #FFFFFF;
    }

    .footer {
        text-align: center;
        color: #667085;
        font-size: 0.82rem;
        padding: 22px 0 10px 0;
    }

    .footer strong {
        color: #4B1721 !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ============================================================
# 4. HEADER
# ============================================================

st.markdown(
    """
    <div class="main-header">
        <h1>🏨 HOTEL CANCELLATION ANALYTICS</h1>
        <p>
            Hotel Booking Cancellation Prediction
            using Feedforward Neural Network and TabNet
            with Explainable AI
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# ============================================================
# 5. LOAD METADATA
# ============================================================

@st.cache_data
def load_metadata():

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata tidak ditemukan: {METADATA_PATH}"
        )

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    required_keys = [
        "raw_feature_columns",
        "numeric_columns",
        "categorical_columns",
        "threshold",
        "transformed_feature_count"
    ]

    for key in required_keys:
        if key not in metadata:
            raise KeyError(
                f"Metadata tidak memiliki key: {key}"
            )

    raw_columns = metadata["raw_feature_columns"]
    numeric_columns = metadata["numeric_columns"]
    categorical_columns = metadata["categorical_columns"]

    if not isinstance(raw_columns, list) or not raw_columns:
        raise ValueError("raw_feature_columns tidak valid.")

    if len(raw_columns) != len(set(raw_columns)):
        raise ValueError("Terdapat fitur duplikat.")

    if set(numeric_columns) & set(categorical_columns):
        raise ValueError(
            "Fitur numerik dan kategorikal saling tumpang tindih."
        )

    if (
        set(numeric_columns) | set(categorical_columns)
    ) != set(raw_columns):
        raise ValueError(
            "Daftar fitur numerik/kategorikal tidak sesuai metadata."
        )

    if TARGET in raw_columns:
        raise ValueError(
            "Target is_canceled tidak boleh menjadi fitur model."
        )

    if any(col in raw_columns for col in IGNORED_COLUMNS):
        raise ValueError(
            "Kolom leakage ditemukan dalam fitur model."
        )

    threshold = float(metadata["threshold"])

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold harus antara 0 dan 1.")

    feature_count = int(metadata["transformed_feature_count"])

    if feature_count <= 0:
        raise ValueError("Jumlah transformed features tidak valid.")

    metadata["threshold"] = threshold
    metadata["transformed_feature_count"] = feature_count

    return metadata


# ============================================================
# 6. LOAD MODELS AND PREPROCESSOR
# ============================================================

@st.cache_resource
def load_models():

    required_files = [
        FNN_PATH,
        TABNET_PATH,
        PREPROCESSOR_PATH
    ]

    missing = [
        str(path)
        for path in required_files
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Artefak berikut tidak ditemukan:\n"
            + "\n".join(missing)
        )

    preprocessor = joblib.load(PREPROCESSOR_PATH)

    fnn_model = tf.keras.models.load_model(
        FNN_PATH,
        compile=False
    )

    tabnet_model = TabNetClassifier()
    tabnet_model.load_model(str(TABNET_PATH))

    return preprocessor, fnn_model, tabnet_model


# ============================================================
# 7. LOAD REFERENCE DATA
# ============================================================

@st.cache_data
def load_reference_data():

    paths = [
        SHAP_DIR / "shap_background_raw.csv",
        SHAP_DIR / "shap_explain_samples_raw.csv"
    ]

    frames = []

    for path in paths:

        if path.exists():

            try:
                frame = pd.read_csv(path)

                if not frame.empty:
                    frames.append(frame)

            except Exception as error:
                warnings.warn(str(error))

    if not frames:
        return pd.DataFrame()

    return (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates()
        .reset_index(drop=True)
    )


# ============================================================
# 8. LOAD EXPERIMENT METRICS
# ============================================================

@st.cache_data
def load_metrics():

    if not METRICS_PATH.exists():
        return None

    metrics = pd.read_csv(METRICS_PATH)

    if metrics.empty:
        return None

    metrics = metrics.loc[
        :,
        ~metrics.columns.astype(str).str.lower().str.startswith(
            "unnamed:"
        )
    ]

    return metrics


# ============================================================
# 9. DATA VALIDATION
# ============================================================

def prepare_input_data(input_data, metadata):

    if not isinstance(input_data, pd.DataFrame):
        raise TypeError("Input harus berupa pandas DataFrame.")

    if input_data.empty:
        raise ValueError("Dataset input kosong.")

    if input_data.columns.duplicated().any():

        duplicated = input_data.columns[
            input_data.columns.duplicated()
        ].tolist()

        raise ValueError(
            f"Terdapat nama kolom duplikat: {duplicated}"
        )

    raw_columns = metadata["raw_feature_columns"]

    missing_columns = [
        col for col in raw_columns
        if col not in input_data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Kolom fitur belum lengkap:\n"
            + ", ".join(missing_columns)
        )

    raw_data = input_data.loc[:, raw_columns].copy()

    for column in metadata["numeric_columns"]:

        try:
            raw_data[column] = pd.to_numeric(
                raw_data[column],
                errors="raise"
            )

        except Exception as error:
            raise ValueError(
                f"Kolom numerik '{column}' memiliki nilai non-numerik."
            ) from error

    return raw_data


# ============================================================
# 10. PREPROCESSING
# ============================================================

def transform_input(raw_data, metadata, preprocessor):

    transformed = preprocessor.transform(raw_data)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    transformed = np.asarray(
        transformed,
        dtype=np.float32
    )

    if transformed.ndim != 2:
        raise ValueError("Hasil preprocessing bukan matriks 2D.")

    expected = metadata["transformed_feature_count"]

    if transformed.shape[1] != expected:
        raise ValueError(
            "Jumlah fitur hasil preprocessing tidak sesuai metadata. "
            f"Expected={expected}, Actual={transformed.shape[1]}"
        )

    if not np.isfinite(transformed).all():
        raise ValueError(
            "Hasil preprocessing mengandung nilai tidak valid."
        )

    return transformed


# ============================================================
# 11. FNN PROBABILITIES
# ============================================================

def get_fnn_probabilities(model, transformed):

    output = np.asarray(
        model.predict(transformed, verbose=0)
    )

    if output.ndim == 2 and output.shape[1] == 1:
        probabilities = output[:, 0]

    elif output.ndim == 2 and output.shape[1] == 2:
        probabilities = output[:, 1]

    elif output.ndim == 1:
        probabilities = output

    else:
        raise ValueError(
            f"Output FNN tidak dikenali: {output.shape}"
        )

    return np.asarray(
        probabilities,
        dtype=np.float64
    ).reshape(-1)


# ============================================================
# 12. ROBUST TABNET CLASS HANDLING
# ============================================================

def normalize_class_label(value):

    """
    Menyamakan representasi label kelas:
    1, 1.0, '1', dan '1.0' dianggap kelas yang sama.
    """

    try:
        numeric_value = float(value)

        if numeric_value.is_integer():
            return int(numeric_value)

        return numeric_value

    except (TypeError, ValueError):
        return str(value).strip()


def get_tabnet_class_labels(model, output_columns):

    """
    Mengambil urutan kelas dari metadata model TabNet.

    Tidak langsung mengasumsikan kolom probabilitas kedua
    sebagai kelas positif tanpa memeriksa urutan kelas.
    """

    possible_attributes = [
        "classes_",
        "classes",
        "preds_mapper"
    ]

    for attribute in possible_attributes:

        value = getattr(model, attribute, None)

        if value is None:
            continue

        # preds_mapper pada beberapa versi TabNet
        # dapat berbentuk dictionary indeks -> label.
        if isinstance(value, dict):

            try:
                labels = [
                    value[index]
                    for index in range(output_columns)
                ]
            except (KeyError, TypeError):
                labels = list(value.values())

        else:

            try:
                labels = np.asarray(value).reshape(-1).tolist()
            except Exception:
                continue

        if len(labels) == output_columns:

            normalized = [
                normalize_class_label(label)
                for label in labels
            ]

            return normalized, attribute

    # Fallback yang hanya aman untuk klasifikasi biner:
    # target notebook diketahui menggunakan label 0 dan 1.
    #
    # TabNetClassifier memetakan kelas sklearn secara berurutan
    # saat training. Jika metadata kelas tidak tersimpan,
    # dua kolom output diasumsikan mengikuti urutan 0, 1.
    if output_columns == 2:

        return [0, 1], "binary_fallback"

    raise ValueError(
        "Urutan kelas TabNet tidak dapat diidentifikasi. "
        f"Jumlah kolom probabilitas={output_columns}. "
        "Periksa kembali artefak TabNet hasil training."
    )


def get_tabnet_probabilities(model, transformed):

    output = np.asarray(
        model.predict_proba(transformed)
    )

    if output.ndim != 2:
        raise ValueError(
            f"Output TabNet tidak valid: {output.shape}"
        )

    if output.shape[1] < 2:
        raise ValueError(
            "TabNet hanya menghasilkan satu kolom probabilitas. "
            "Model mungkin dilatih dengan satu kelas saja. "
            f"Output shape: {output.shape}"
        )

    classes, class_source = get_tabnet_class_labels(
        model,
        output.shape[1]
    )

    positive_indices = [
        index
        for index, label in enumerate(classes)
        if normalize_class_label(label) == 1
    ]

    if len(positive_indices) != 1:

        raise ValueError(
            "Kelas positif 1 tidak dapat ditentukan pada TabNet. "
            f"Kelas terdeteksi: {classes}. "
            f"Sumber metadata: {class_source}. "
            "Periksa label target saat training dan artefak model."
        )

    positive_index = positive_indices[0]

    probabilities = output[:, positive_index]

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    ).reshape(-1)

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Probabilitas TabNet mengandung nilai tidak valid."
        )

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError(
            "Probabilitas TabNet berada di luar rentang 0–1."
        )

    return probabilities


# ============================================================
# 13. GENERAL PREDICTION
# ============================================================

def predict_reservations(
    input_data,
    selected_model,
    metadata,
    preprocessor,
    fnn_model,
    tabnet_model
):

    raw_data = prepare_input_data(
        input_data,
        metadata
    )

    transformed = transform_input(
        raw_data,
        metadata,
        preprocessor
    )

    if selected_model == "FNN":

        probabilities = get_fnn_probabilities(
            fnn_model,
            transformed
        )

    elif selected_model == "TabNet":

        probabilities = get_tabnet_probabilities(
            tabnet_model,
            transformed
        )

    else:
        raise ValueError("Model tidak dikenal.")

    if len(probabilities) != len(raw_data):
        raise ValueError(
            "Jumlah prediksi tidak sama dengan jumlah input."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Probabilitas model tidak valid."
        )

    if (
        np.any(probabilities < 0)
        or np.any(probabilities > 1)
    ):
        raise ValueError(
            "Probabilitas berada di luar rentang 0–1."
        )

    threshold = metadata["threshold"]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    result = raw_data.copy()

    result["model"] = selected_model
    result["probability_canceled"] = probabilities
    result["prediction"] = predictions

    result["prediction_label"] = np.where(
        predictions == 1,
        "Canceled",
        "Not Canceled"
    )

    return result


# ============================================================
# 14. CLASSIFICATION EVALUATION
# ============================================================

def evaluate_predictions(y_true, y_pred, probabilities):

    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    probabilities = np.asarray(probabilities).astype(float)

    if len(y_true) != len(y_pred):
        raise ValueError(
            "Jumlah label aktual dan prediksi tidak sama."
        )

    if len(y_true) == 0:
        raise ValueError("Tidak ada label aktual untuk evaluasi.")

    if not set(np.unique(y_true)).issubset({0, 1}):
        raise ValueError(
            "Label aktual harus menggunakan kelas 0 dan 1."
        )

    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),

        "Precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "Recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "F1-Score": f1_score(
            y_true,
            y_pred,
            zero_division=0
        )
    }

    if len(np.unique(y_true)) == 2:

        metrics["ROC-AUC"] = roc_auc_score(
            y_true,
            probabilities
        )

        metrics["PR-AUC"] = average_precision_score(
            y_true,
            probabilities
        )

    else:

        metrics["ROC-AUC"] = np.nan
        metrics["PR-AUC"] = np.nan

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[
            "Not Canceled",
            "Canceled"
        ],
        output_dict=True,
        zero_division=0
    )

    return metrics, cm, report


def display_evaluation(y_true, result):

    y_pred = result["prediction"].to_numpy()

    probabilities = result[
        "probability_canceled"
    ].to_numpy()

    metrics, cm, report = evaluate_predictions(
        y_true,
        y_pred,
        probabilities
    )

    st.markdown("---")
    st.subheader("Evaluation Metrics")

    st.info(
        "Metrik dihitung dengan membandingkan prediksi model "
        "terhadap label aktual is_canceled."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Accuracy",
        f"{metrics['Accuracy']:.2%}"
    )

    c2.metric(
        "Precision",
        f"{metrics['Precision']:.2%}"
    )

    c3.metric(
        "Recall",
        f"{metrics['Recall']:.2%}"
    )

    c4.metric(
        "F1-Score",
        f"{metrics['F1-Score']:.2%}"
    )

    c5, c6 = st.columns(2)

    if np.isfinite(metrics["ROC-AUC"]):

        c5.metric(
            "ROC-AUC",
            f"{metrics['ROC-AUC']:.4f}"
        )

        c6.metric(
            "PR-AUC",
            f"{metrics['PR-AUC']:.4f}"
        )

    else:

        c5.metric("ROC-AUC", "N/A")
        c6.metric("PR-AUC", "N/A")

        st.warning(
            "ROC-AUC dan PR-AUC tidak dapat dihitung "
            "karena label aktual hanya memiliki satu kelas."
        )

    st.markdown("---")
    st.subheader("Confusion Matrix")

    cm_df = pd.DataFrame(
        cm,
        index=[
            "Actual Not Canceled",
            "Actual Canceled"
        ],
        columns=[
            "Predicted Not Canceled",
            "Predicted Canceled"
        ]
    )

    st.dataframe(
        cm_df,
        use_container_width=True
    )

    st.bar_chart(
        cm_df.T,
        use_container_width=True
    )

    st.markdown("---")
    st.subheader("Classification Report")

    report_df = pd.DataFrame(report).T

    st.dataframe(
        report_df.style.format({
            "precision": "{:.4f}",
            "recall": "{:.4f}",
            "f1-score": "{:.4f}",
            "support": "{:.0f}"
        }),
        use_container_width=True
    )

    st.caption(
        "Precision mengukur ketepatan prediksi suatu kelas. "
        "Recall mengukur kemampuan menemukan seluruh data "
        "pada kelas tersebut. F1-score merupakan harmonic "
        "mean dari precision dan recall."
    )

    return metrics


# ============================================================
# 15. EXPERIMENT FIGURES
# ============================================================

def display_experiment_figures():

    figures = [
        (
            "FNN Training History",
            FIGURE_DIR / "fnn_training_history.png"
        ),
        (
            "ROC and Precision-Recall Comparison",
            FIGURE_DIR / "roc_pr_comparison.png"
        ),
        (
            "Confusion Matrix Comparison",
            FIGURE_DIR / "confusion_matrices.png"
        ),
        (
            "SHAP Summary - FNN",
            FIGURE_DIR / "shap_summary_fnn.png"
        )
    ]

    found = False

    for title, path in figures:

        if path.exists():

            found = True

            st.subheader(title)

            st.image(
                str(path),
                use_container_width=True
            )

    if not found:
        st.info(
            "Belum ada gambar eksperimen pada results/figures."
        )


# ============================================================
# 16. MODEL METRICS DISPLAY
# ============================================================

def display_model_metrics():

    metrics = load_metrics()

    if metrics is None:
        st.warning(
            "File model_comparison_test.csv belum ditemukan."
        )
        return

    st.subheader("Performance Comparison")

    st.dataframe(
        metrics,
        use_container_width=True,
        hide_index=True
    )

    numeric = metrics.copy()

    for column in numeric.columns:
        numeric[column] = pd.to_numeric(
            numeric[column],
            errors="coerce"
        )

    numeric = (
        numeric
        .select_dtypes(include="number")
        .dropna(axis=1, how="all")
        .dropna(axis=0, how="all")
    )

    if not numeric.empty:

        st.subheader("Evaluation Metrics Visualization")

        st.bar_chart(
            numeric,
            use_container_width=True
        )


# ============================================================
# 17. SHAP DISPLAY
# ============================================================

def display_shap():

    st.subheader("Explainable AI - SHAP")

    st.info(
        "SHAP pada eksperimen ini digunakan untuk menjelaskan "
        "Feedforward Neural Network (FNN), bukan TabNet."
    )

    shap_plot = FIGURE_DIR / "shap_summary_fnn.png"

    if shap_plot.exists():

        st.image(
            str(shap_plot),
            use_container_width=True
        )

    shap_values_path = SHAP_DIR / "fnn_shap_values.npy"
    feature_names_path = SHAP_DIR / "shap_feature_names.json"

    if not shap_values_path.exists():
        st.warning("fnn_shap_values.npy tidak ditemukan.")
        return

    if not feature_names_path.exists():
        st.warning("shap_feature_names.json tidak ditemukan.")
        return

    try:

        shap_values = np.load(shap_values_path)

        with open(
            feature_names_path,
            "r",
            encoding="utf-8"
        ) as file:
            feature_names = json.load(file)

        if shap_values.ndim == 3:

            if shap_values.shape[-1] == 1:
                shap_values = shap_values[..., 0]

            else:
                st.warning(
                    "Format SHAP memiliki beberapa output. "
                    "Periksa artefak SHAP."
                )
                return

        if shap_values.ndim != 2:
            st.warning("Dimensi SHAP tidak valid.")
            return

        if shap_values.shape[1] != len(feature_names):
            st.warning(
                "Jumlah fitur SHAP tidak sesuai feature names."
            )
            return

        if not np.isfinite(shap_values).all():
            st.warning(
                "SHAP values mengandung nilai tidak valid."
            )
            return

        importance = np.mean(
            np.abs(shap_values),
            axis=0
        )

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Mean Absolute SHAP": importance
        }).sort_values(
            "Mean Absolute SHAP",
            ascending=False
        )

        st.subheader(
            "Feature Importance berdasarkan SHAP"
        )

        st.caption(
            "Semakin tinggi mean absolute SHAP, semakin besar "
            "kontribusi absolut rata-rata fitur terhadap output FNN."
        )

        top_features = importance_df.head(20)

        st.dataframe(
            top_features,
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            top_features.set_index("Feature"),
            use_container_width=True
        )

    except Exception as error:
        st.error(f"Gagal membaca artefak SHAP: {error}")


# ============================================================
# 18. SINGLE PREDICTION FORM
# ============================================================

def single_prediction_form(metadata, reference_data):

    raw_columns = metadata["raw_feature_columns"]
    numeric_columns = metadata["numeric_columns"]
    categorical_columns = metadata["categorical_columns"]

    input_values = {}

    with st.form("single_prediction_form"):

        st.markdown("### Reservation Information")

        st.caption(
            "Masukkan karakteristik reservasi untuk "
            "memperoleh estimasi kemungkinan pembatalan."
        )

        columns = st.columns(2)

        for index, feature in enumerate(raw_columns):

            with columns[index % 2]:

                if feature in numeric_columns:

                    default_value = 0.0

                    if (
                        not reference_data.empty
                        and feature in reference_data.columns
                    ):

                        series = pd.to_numeric(
                            reference_data[feature],
                            errors="coerce"
                        ).dropna()

                        if not series.empty:
                            default_value = float(series.median())

                    input_values[feature] = st.number_input(
                        feature,
                        value=default_value,
                        format="%.4f",
                        key=f"single_{feature}"
                    )

                elif feature in categorical_columns:

                    options = []

                    if (
                        not reference_data.empty
                        and feature in reference_data.columns
                    ):

                        options = sorted(
                            reference_data[feature]
                            .dropna()
                            .astype(str)
                            .unique()
                            .tolist()
                        )

                    if options:

                        input_values[feature] = st.selectbox(
                            feature,
                            options=options,
                            key=f"single_{feature}"
                        )

                    else:

                        input_values[feature] = st.text_input(
                            feature,
                            key=f"single_{feature}"
                        )

        selected_model = st.selectbox(
            "Prediction Model",
            ["FNN", "TabNet"],
            key="single_prediction_model"
        )

        submitted = st.form_submit_button(
            "Predict Reservation",
            type="primary",
            use_container_width=True
        )

    input_df = pd.DataFrame(
        [input_values],
        columns=raw_columns
    )

    return submitted, input_df, selected_model


# ============================================================
# 19. LOAD APPLICATION COMPONENTS
# ============================================================

try:

    metadata = load_metadata()

    preprocessor, fnn_model, tabnet_model = load_models()

    reference_data = load_reference_data()

except Exception as error:

    st.error(
        "Aplikasi belum dapat memuat model atau artefak."
    )

    st.exception(error)

    st.stop()


# ============================================================
# 20. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown("## 🏨 HOTEL ANALYTICS")
st.sidebar.caption("FNN | TabNet | Explainable AI")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "MAIN NAVIGATION",
    [
        "Dashboard",
        "Prediksi Reservasi",
        "Prediksi Batch CSV",
        "Perbandingan Model",
        "Explainable AI (SHAP)",
        "Tentang Proyek"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Model Configuration")

st.sidebar.write(
    f"Threshold: {metadata['threshold']:.4f}"
)

st.sidebar.write(
    f"Raw Features: {len(metadata['raw_feature_columns'])}"
)

st.sidebar.write("Available Models: FNN and TabNet")


# ============================================================
# 21. DASHBOARD
# ============================================================

if page == "Dashboard":

    st.title("Dashboard Overview")

    st.write(
        "Ringkasan eksperimen klasifikasi pembatalan reservasi hotel."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Original Dataset",
        f"{metadata.get('dataset_rows_original', 0):,}"
    )

    col2.metric(
        "After Deduplication",
        f"{metadata.get('dataset_rows_after_deduplication', 0):,}"
    )

    col3.metric(
        "Input Features",
        len(metadata["raw_feature_columns"])
    )

    col4.metric(
        "Classification Models",
        "2"
    )

    st.markdown("---")
    display_model_metrics()

    st.markdown("---")
    st.subheader("Experiment Visualizations")
    display_experiment_figures()


# ============================================================
# 22. SINGLE PREDICTION
# ============================================================

elif page == "Prediksi Reservasi":

    st.title("Reservation Prediction")

    st.write(
        "Prediksi kemungkinan pembatalan satu reservasi hotel."
    )

    submitted, input_df, selected_model = single_prediction_form(
        metadata,
        reference_data
    )

    if submitted:

        try:

            result = predict_reservations(
                input_df,
                selected_model,
                metadata,
                preprocessor,
                fnn_model,
                tabnet_model
            )

            probability = float(
                result["probability_canceled"].iloc[0]
            )

            prediction = int(
                result["prediction"].iloc[0]
            )

            st.markdown("---")
            st.subheader("Prediction Result")

            if prediction == 1:

                st.error(
                    "Prediksi: Reservasi berpotensi dibatalkan."
                )

            else:

                st.success(
                    "Prediksi: Reservasi diperkirakan tidak dibatalkan."
                )

            col1, col2 = st.columns(2)

            col1.metric(
                "Cancellation Probability",
                f"{probability:.2%}"
            )

            col2.metric(
                "Predicted Class",
                "Canceled (1)" if prediction == 1
                else "Not Canceled (0)"
            )

            st.progress(
                float(np.clip(probability, 0, 1))
            )

            st.caption(
                f"Model: {selected_model} | "
                f"Decision Threshold: {metadata['threshold']:.4f}"
            )

            probability_chart = pd.DataFrame(
                {
                    "Probability": [
                        probability,
                        1 - probability
                    ]
                },
                index=["Canceled", "Not Canceled"]
            )

            st.subheader("Prediction Probability")

            st.bar_chart(
                probability_chart,
                use_container_width=True
            )

            with st.expander("View Input Data"):
                st.dataframe(
                    input_df,
                    use_container_width=True
                )

        except Exception as error:
            st.error(f"Prediksi gagal: {error}")


# ============================================================
# 23. BATCH PREDICTION AND EVALUATION
# ============================================================

elif page == "Prediksi Batch CSV":

    st.title("Batch Prediction and Evaluation")

    st.write(
        "Unggah CSV reservasi untuk melakukan prediksi "
        "atau evaluasi menggunakan label aktual."
    )

    raw_columns = metadata["raw_feature_columns"]

    st.markdown("### Download Input Template")

    if not reference_data.empty:

        template_df = (
            reference_data
            .reindex(columns=raw_columns)
            .head(5)
        )

    else:

        template_df = pd.DataFrame(
            columns=raw_columns
        )

    st.download_button(
        "Download CSV Template",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="batch_prediction_template.csv",
        mime="text/csv"
    )

    st.caption(
        "Gunakan fitur mentah sebelum preprocessing. "
        "Dataset original Hotel Booking Demand juga dapat diunggah."
    )

    selected_model = st.selectbox(
        "Select Prediction Model",
        ["FNN", "TabNet"],
        key="batch_model"
    )

    uploaded_file = st.file_uploader(
        "Upload Reservation CSV",
        type=["csv"],
        key="batch_csv"
    )

    if uploaded_file is not None:

        try:

            batch_df = pd.read_csv(uploaded_file)

            if batch_df.empty:
                raise ValueError("CSV tidak memiliki data.")

            if batch_df.columns.duplicated().any():
                raise ValueError(
                    "CSV memiliki nama kolom duplikat."
                )

            st.subheader("Uploaded Data Preview")

            st.dataframe(
                batch_df.head(10),
                use_container_width=True
            )

            # ------------------------------------------------
            # A. TARGET SEPARATION
            # ------------------------------------------------

            has_target = TARGET in batch_df.columns

            if has_target:

                st.info(
                    "Kolom is_canceled ditemukan. Kolom ini "
                    "digunakan sebagai label aktual evaluasi, "
                    "bukan sebagai input model."
                )

                y_true_series = pd.to_numeric(
                    batch_df[TARGET],
                    errors="coerce"
                )

                if y_true_series.isna().any():
                    raise ValueError(
                        "Kolom is_canceled memiliki nilai kosong "
                        "atau non-numerik."
                    )

                if not y_true_series.isin([0, 1]).all():
                    raise ValueError(
                        "Kolom is_canceled hanya boleh berisi 0 dan 1."
                    )

                y_true = y_true_series.astype(int).to_numpy()

                prediction_input = batch_df.drop(
                    columns=[TARGET]
                ).copy()

            else:

                y_true = None
                prediction_input = batch_df.copy()

                st.info(
                    "Kolom is_canceled tidak ditemukan. "
                    "Mode prediksi saja akan dijalankan."
                )

            # ------------------------------------------------
            # B. IGNORE ORIGINAL DATASET COLUMNS
            # ------------------------------------------------

            ignored_found = [
                col for col in IGNORED_COLUMNS
                if col in prediction_input.columns
            ]

            if ignored_found:

                prediction_input = prediction_input.drop(
                    columns=ignored_found
                )

                st.warning(
                    "Kolom original berikut otomatis diabaikan: "
                    + ", ".join(ignored_found)
                )

            # ------------------------------------------------
            # C. FEATURE VALIDATION
            # ------------------------------------------------

            expected_columns = set(raw_columns)
            provided_columns = set(prediction_input.columns)

            missing_columns = sorted(
                expected_columns - provided_columns
            )

            extra_columns = sorted(
                provided_columns - expected_columns
            )

            if missing_columns:

                st.error(
                    "Kolom fitur berikut belum tersedia: "
                    + ", ".join(missing_columns)
                )

            if extra_columns:

                st.error(
                    "Kolom tambahan tidak dikenal: "
                    + ", ".join(extra_columns)
                )

            # ------------------------------------------------
            # D. REORDER FEATURES
            # ------------------------------------------------

            if not missing_columns and not extra_columns:

                prediction_input = prediction_input.loc[
                    :, raw_columns
                ].copy()

                st.success(
                    "Struktur dataset sesuai. "
                    f"{len(raw_columns)} fitur siap diproses."
                )

                # --------------------------------------------
                # E. MISSING VALUES
                # --------------------------------------------

                missing_summary = (
                    prediction_input.isna()
                    .sum()
                    .loc[lambda x: x > 0]
                )

                if not missing_summary.empty:

                    st.warning(
                        "Dataset mengandung missing values. "
                        "Nilai kosong akan ditangani oleh preprocessor "
                        "jika pipeline training memiliki imputasi."
                    )

                    with st.expander(
                        "Lihat ringkasan missing values"
                    ):

                        st.dataframe(
                            missing_summary.rename(
                                "Jumlah Missing Values"
                            ).to_frame(),
                            use_container_width=True
                        )

                # --------------------------------------------
                # F. RUN BATCH PREDICTION
                # --------------------------------------------

                if st.button(
                    "Run Batch Prediction",
                    type="primary",
                    use_container_width=True
                ):

                    with st.spinner("Memproses prediksi..."):

                        result = predict_reservations(
                            prediction_input,
                            selected_model,
                            metadata,
                            preprocessor,
                            fnn_model,
                            tabnet_model
                        )

                    st.success(
                        f"Prediksi berhasil untuk {len(result):,} reservasi."
                    )

                    # ----------------------------------------
                    # PREDICTION RESULTS
                    # ----------------------------------------

                    st.markdown("---")
                    st.subheader("Prediction Results")

                    if y_true is not None:

                        result["actual_is_canceled"] = y_true

                        result["actual_label"] = np.where(
                            y_true == 1,
                            "Canceled",
                            "Not Canceled"
                        )

                        result["correct_prediction"] = (
                            result["prediction"].to_numpy() == y_true
                        )

                    st.dataframe(
                        result,
                        use_container_width=True,
                        hide_index=True
                    )

                    # ----------------------------------------
                    # PREDICTION SUMMARY
                    # ----------------------------------------

                    st.markdown("---")
                    st.subheader("Prediction Summary")

                    total = len(result)

                    canceled_count = int(
                        (result["prediction"] == 1).sum()
                    )

                    not_canceled_count = int(
                        (result["prediction"] == 0).sum()
                    )

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Total Reservations",
                        f"{total:,}"
                    )

                    col2.metric(
                        "Predicted Canceled",
                        f"{canceled_count:,}",
                        f"{canceled_count / total:.2%}"
                    )

                    col3.metric(
                        "Predicted Not Canceled",
                        f"{not_canceled_count:,}",
                        f"{not_canceled_count / total:.2%}"
                    )

                    # ----------------------------------------
                    # GRAPH 1: CLASS DISTRIBUTION
                    # ----------------------------------------

                    st.markdown("---")
                    st.subheader("Prediction Class Distribution")

                    prediction_counts = pd.DataFrame(
                        {
                            "Number of Reservations": [
                                not_canceled_count,
                                canceled_count
                            ]
                        },
                        index=["Not Canceled", "Canceled"]
                    )

                    st.bar_chart(
                        prediction_counts,
                        use_container_width=True
                    )

                    # ----------------------------------------
                    # GRAPH 2: PROBABILITY DISTRIBUTION
                    # ----------------------------------------

                    st.markdown("---")
                    st.subheader(
                        "Cancellation Probability Distribution"
                    )

                    probability_values = result[
                        "probability_canceled"
                    ].astype(float)

                    bins = np.linspace(0, 1, 11)

                    labels = [
                        f"{int(bins[i] * 100)}–"
                        f"{int(bins[i + 1] * 100)}%"
                        for i in range(len(bins) - 1)
                    ]

                    categories = pd.cut(
                        probability_values,
                        bins=bins,
                        labels=labels,
                        include_lowest=True
                    )

                    distribution = (
                        categories
                        .value_counts(sort=False)
                        .reindex(labels, fill_value=0)
                    )

                    probability_chart = pd.DataFrame(
                        {
                            "Number of Reservations":
                                distribution.values
                        },
                        index=labels
                    )

                    st.bar_chart(
                        probability_chart,
                        use_container_width=True
                    )

                    # ----------------------------------------
                    # PROBABILITY STATISTICS
                    # ----------------------------------------

                    st.markdown("---")
                    st.subheader("Probability Statistics")

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Average Probability",
                        f"{probability_values.mean():.2%}"
                    )

                    c2.metric(
                        "Highest Probability",
                        f"{probability_values.max():.2%}"
                    )

                    c3.metric(
                        "Lowest Probability",
                        f"{probability_values.min():.2%}"
                    )

                    # ----------------------------------------
                    # ACTUAL VS PREDICTED AND EVALUATION
                    # ----------------------------------------

                    if y_true is not None:

                        st.markdown("---")
                        st.subheader("Actual vs Predicted Distribution")

                        actual_counts = (
                            pd.Series(y_true)
                            .value_counts()
                            .reindex([0, 1], fill_value=0)
                        )

                        predicted_counts = (
                            result["prediction"]
                            .value_counts()
                            .reindex([0, 1], fill_value=0)
                        )

                        comparison_df = pd.DataFrame(
                            {
                                "Actual": [
                                    actual_counts.loc[0],
                                    actual_counts.loc[1]
                                ],
                                "Predicted": [
                                    predicted_counts.loc[0],
                                    predicted_counts.loc[1]
                                ]
                            },
                            index=["Not Canceled", "Canceled"]
                        )

                        st.bar_chart(
                            comparison_df,
                            use_container_width=True
                        )

                        display_evaluation(
                            y_true,
                            result
                        )

                        correct_count = int(
                            result["correct_prediction"].sum()
                        )

                        incorrect_count = total - correct_count

                        c1, c2 = st.columns(2)

                        c1.metric(
                            "Correct Predictions",
                            f"{correct_count:,}"
                        )

                        c2.metric(
                            "Incorrect Predictions",
                            f"{incorrect_count:,}"
                        )

                    else:

                        st.info(
                            "Metrik Accuracy, Precision, Recall, "
                            "F1-score, ROC-AUC, dan Confusion Matrix "
                            "tidak dapat dihitung tanpa label aktual "
                            "is_canceled."
                        )

                    # ----------------------------------------
                    # DOWNLOAD
                    # ----------------------------------------

                    st.markdown("---")

                    st.download_button(
                        "Download Prediction Results",
                        data=result.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name=(
                            f"prediction_results_"
                            f"{selected_model.lower()}.csv"
                        ),
                        mime="text/csv",
                        use_container_width=True
                    )

        except Exception as error:

            st.error(
                f"Gagal memproses file CSV: {error}"
            )


# ============================================================
# 24. MODEL COMPARISON
# ============================================================

elif page == "Perbandingan Model":

    st.title("Model Performance Comparison")

    st.write(
        "Perbandingan performa FNN dan TabNet "
        "berdasarkan hasil evaluasi test set."
    )

    display_model_metrics()

    st.markdown("---")
    display_experiment_figures()


# ============================================================
# 25. EXPLAINABLE AI
# ============================================================

elif page == "Explainable AI (SHAP)":

    st.title("Explainable Artificial Intelligence")

    st.write(
        "Interpretasi fitur yang berkontribusi terhadap "
        "prediksi pembatalan reservasi hotel."
    )

    display_shap()


# ============================================================
# 26. ABOUT PROJECT
# ============================================================

elif page == "Tentang Proyek":

    st.title("Tentang Proyek")

    st.markdown(
        """
        Halaman ini menjelaskan latar belakang, tujuan, dataset,
        pendekatan eksperimen, serta teknologi yang digunakan
        dalam pengembangan aplikasi **Hotel Cancellation Analytics**.
        """
    )

    st.markdown("---")

    # 1. PROJECT OVERVIEW
    st.header("1. Gambaran Umum Penelitian")
    st.markdown(
        """
        Pembatalan reservasi merupakan salah satu permasalahan dalam
        operasional industri perhotelan. Pembatalan dapat memengaruhi
        perencanaan kapasitas kamar, pengelolaan ketersediaan kamar,
        serta potensi pendapatan hotel.

        Penelitian ini menerapkan pendekatan *machine learning* untuk
        mengklasifikasikan apakah suatu reservasi hotel berpotensi
        dibatalkan atau tidak berdasarkan karakteristik pemesanan dan
        informasi reservasi.

        Penelitian berfokus pada perbandingan dua pendekatan, yaitu
        **Feedforward Neural Network (FNN)** dan **TabNet**. Selain
        membandingkan performa klasifikasi, penelitian menggunakan
        **SHAP (SHapley Additive exPlanations)** untuk membantu
        menjelaskan kontribusi fitur terhadap prediksi model FNN.
        """
    )

    st.markdown("---")

    # 2. RESEARCH OBJECTIVES
    st.header("2. Tujuan Penelitian")
    st.markdown(
        """
        1. Membangun model klasifikasi untuk memprediksi pembatalan
           reservasi hotel berdasarkan karakteristik data pemesanan.
        2. Menerapkan Feedforward Neural Network (FNN) dan TabNet
           sebagai dua model yang dibandingkan.
        3. Mengevaluasi dan membandingkan performa kedua model
           menggunakan metrik klasifikasi pada data pengujian.
        4. Menggunakan SHAP untuk mengidentifikasi fitur yang memiliki
           kontribusi terhadap output prediksi FNN.
        5. Mengimplementasikan model terlatih ke dalam aplikasi web
           agar prediksi dan hasil eksperimen dapat diakses secara
           interaktif.
        """
    )

    st.markdown("---")

    # 3. DATASET DESCRIPTION
    st.header("3. Dataset Penelitian")
    st.markdown(
        """
        Penelitian menggunakan **Hotel Booking Demand Dataset** yang
        tersedia melalui Kaggle. Dataset berisi informasi reservasi
        hotel, termasuk karakteristik waktu pemesanan, lama menginap,
        jumlah tamu, tipe pelanggan, kanal distribusi, jenis deposit,
        serta karakteristik reservasi lainnya.

        **Sumber dataset:**
        [Hotel Booking Demand Dataset – Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)

        **Variabel target: `is_canceled`**
        - `0`: Not Canceled
        - `1`: Canceled
        """
    )
    st.info(
        "Kolom `is_canceled` merupakan label yang ingin diprediksi, "
        "bukan fitur masukan model. Apabila tersedia pada CSV yang "
        "diunggah, kolom ini dipisahkan sebagai label aktual untuk evaluasi."
    )

    st.markdown("---")

    # 4. DATA PREPROCESSING
    st.header("4. Tahapan Pengolahan Data")
    st.markdown(
        """
        Tahapan pengolahan data dalam eksperimen meliputi:

        1. **Data Preparation** – memuat dataset dan memeriksa struktur,
           tipe data, serta kelengkapan informasi.
        2. **Data Cleaning** – menangani permasalahan kualitas data
           sesuai prosedur preprocessing pada eksperimen.
        3. **Feature Selection** – memisahkan variabel target dari fitur
           masukan. Kolom `reservation_status` dan
           `reservation_status_date` tidak digunakan sebagai fitur
           karena berkaitan dengan status akhir reservasi dan berpotensi
           menyebabkan *data leakage*.
        4. **Feature Preprocessing** – memproses fitur numerik dan
           kategorikal menggunakan preprocessor yang telah dilatih
           pada data training.
        5. **Model Training and Evaluation** – melatih FNN dan TabNet,
           kemudian mengevaluasi performanya menggunakan data pengujian.
        """
    )
    st.warning(
        "Aplikasi tidak melakukan fitting ulang terhadap preprocessor. "
        "Data masukan diproses menggunakan `preprocessor.transform()` "
        "agar representasi fitur mengikuti preprocessing saat pelatihan model."
    )

    st.markdown("---")

    # 5. MACHINE LEARNING MODELS
    st.header("5. Model Machine Learning")
    model_col1, model_col2 = st.columns(2)

    with model_col1:
        st.subheader("Feedforward Neural Network (FNN)")
        st.markdown(
            """
            FNN merupakan arsitektur jaringan saraf tiruan yang
            memproses informasi dari lapisan input menuju lapisan
            output melalui lapisan tersembunyi. Dalam penelitian ini,
            FNN digunakan untuk mempelajari hubungan antara
            karakteristik reservasi dan kemungkinan pembatalan.
            """
        )

    with model_col2:
        st.subheader("TabNet")
        st.markdown(
            """
            TabNet merupakan arsitektur deep learning untuk data
            tabular. Model ini menggunakan mekanisme *sequential
            attention* untuk menentukan fitur yang digunakan pada
            tahapan pengambilan keputusan. TabNet digunakan sebagai
            model pembanding terhadap FNN.
            """
        )

    st.markdown(
        "Kedua model menggunakan data dan tahapan preprocessing "
        "yang disesuaikan dengan eksperimen. Perbandingan performa "
        "dilakukan berdasarkan hasil evaluasi pada data pengujian."
    )

    st.markdown("---")

    # 6. MODEL EVALUATION
    st.header("6. Evaluasi Model")
    st.markdown(
        "Evaluasi dilakukan untuk mengetahui kemampuan model dalam "
        "mengklasifikasikan reservasi ke kelas *Canceled* dan *Not Canceled*."
    )

    metric_data = {
        "Metrik": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"],
        "Penjelasan": [
            "Proporsi seluruh prediksi yang benar.",
            "Ketepatan prediksi pada kelas positif.",
            "Kemampuan model menemukan data kelas positif.",
            "Rata-rata harmonis antara precision dan recall.",
            "Kemampuan model membedakan dua kelas pada berbagai threshold.",
            "Average Precision yang merangkum performa precision-recall."
        ]
    }
    st.dataframe(pd.DataFrame(metric_data), use_container_width=True, hide_index=True)
    st.markdown(
        "Evaluasi juga ditampilkan menggunakan **Confusion Matrix** dan "
        "**Classification Report** untuk memberikan gambaran lebih rinci "
        "mengenai hasil klasifikasi setiap kelas."
    )

    st.markdown("---")

    # 7. EXPLAINABLE AI
    st.header("7. Explainable Artificial Intelligence (SHAP)")
    st.markdown(
        """
        Penelitian menggunakan **SHAP (SHapley Additive exPlanations)**
        sebagai pendekatan Explainable AI. SHAP digunakan untuk
        menganalisis kontribusi fitur terhadap output prediksi model
        Feedforward Neural Network.

        Hasil interpretasi ditampilkan melalui:
        - **SHAP Summary Plot:** distribusi kontribusi fitur terhadap
          output prediksi.
        - **Mean Absolute SHAP:** tingkat kepentingan fitur berdasarkan
          rata-rata nilai absolut SHAP.
        """
    )
    st.info(
        "Batas interpretasi: SHAP pada implementasi ini digunakan untuk "
        "menjelaskan FNN. Hasil SHAP tidak digunakan untuk menyatakan "
        "bahwa model TabNet telah dijelaskan menggunakan SHAP."
    )

    st.markdown("---")

    # 8. APPLICATION FEATURES
    st.header("8. Fitur Aplikasi")
    feature_data = {
        "Fitur": [
            "Dashboard", "Prediksi Reservasi", "Prediksi Batch CSV",
            "Perbandingan Model", "Explainable AI (SHAP)", "Tentang Proyek"
        ],
        "Deskripsi": [
            "Menampilkan ringkasan dataset, hasil eksperimen, dan visualisasi.",
            "Melakukan prediksi pembatalan untuk satu data reservasi.",
            "Melakukan prediksi beberapa reservasi melalui file CSV.",
            "Menampilkan perbandingan performa FNN dan TabNet.",
            "Menampilkan interpretasi kontribusi fitur terhadap prediksi FNN.",
            "Menjelaskan tujuan, dataset, metode, dan implementasi penelitian."
        ]
    }
    st.dataframe(pd.DataFrame(feature_data), use_container_width=True, hide_index=True)

    st.markdown("---")

    # 9. SYSTEM LIMITATIONS
    st.header("9. Batasan Sistem")
    st.markdown(
        """
        1. Prediksi bergantung pada model dan artefak preprocessing
           yang dihasilkan dari eksperimen penelitian.
        2. Hasil prediksi merupakan estimasi berdasarkan pola yang
           dipelajari model, bukan kepastian bahwa reservasi akan
           dibatalkan atau tidak.
        3. Kualitas prediksi dipengaruhi oleh kesesuaian data masukan
           dengan fitur dan karakteristik data pelatihan.
        4. Evaluasi metrik hanya dapat dilakukan apabila file yang
           diunggah memiliki label aktual `is_canceled`.
        5. Interpretasi SHAP yang disediakan pada aplikasi ini
           terbatas pada model FNN.
        """
    )

    st.markdown("---")

    # 10. TECHNICAL INFORMATION
    st.header("10. Informasi Teknis Model")
    info_col1, info_col2, info_col3 = st.columns(3)
    info_col1.metric("Raw Input Features", len(metadata["raw_feature_columns"]))
    info_col2.metric("Transformed Features", metadata["transformed_feature_count"])
    info_col3.metric("Classification Models", "2")

    technical_info = {
        "Informasi": [
            "Dataset", "Target Variable", "Target Classes", "Model 1",
            "Model 2", "Preprocessing", "Explainability", "Decision Threshold"
        ],
        "Nilai": [
            "Hotel Booking Demand", TARGET,
            "0 = Not Canceled; 1 = Canceled",
            "Feedforward Neural Network", "TabNet",
            "Fitted training preprocessor", "SHAP untuk FNN",
            f"{metadata['threshold']:.4f}"
        ]
    }
    st.dataframe(pd.DataFrame(technical_info), use_container_width=True, hide_index=True)

    with st.expander("Lihat Daftar Fitur Masukan Model"):
        st.markdown(
            f"Jumlah fitur mentah yang digunakan: "
            f"**{len(metadata['raw_feature_columns'])} fitur**."
        )
        st.markdown("**Fitur numerik:**")
        st.write(metadata["numeric_columns"])
        st.markdown("**Fitur kategorikal:**")
        st.write(metadata["categorical_columns"])

    with st.expander("Lihat Metadata Eksperimen"):
        st.json(metadata)

    st.markdown("---")

    # 11. DATASET SOURCE
    st.header("11. Sumber Dataset")
    st.markdown(
        "Dataset penelitian: **Hotel Booking Demand Dataset**. "
        "Dataset digunakan sebagai sumber data eksperimen klasifikasi "
        "pembatalan reservasi hotel."
    )
    st.link_button(
        "Buka Dataset di Kaggle",
        "https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand",
        use_container_width=True
    )

    st.caption(
        "Hotel Cancellation Analytics | Feedforward Neural Network | "
        "TabNet | Explainable AI"
    )


# ============================================================
# 27. FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        <strong>Hotel Cancellation Analytics</strong><br>
        Feedforward Neural Network | TabNet | Explainable AI<br>
        Final Exam - Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)
