from pathlib import Path
import json
import sys
import importlib.util
import warnings

import streamlit as st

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
# 2. DEPENDENCY IMPORTS AND DIAGNOSTICS
# ============================================================

# Diagnostik khusus joblib.
# Jika import gagal, aplikasi menampilkan penyebab aslinya.
try:
    import joblib
except Exception as error:
    st.error("Gagal mengimpor library joblib.")
    st.write("Python version:", sys.version)
    st.write("Python executable:", sys.executable)

    try:
        st.write(
            "Joblib module location:",
            importlib.util.find_spec("joblib")
        )
    except Exception as diagnostic_error:
        st.write("Diagnostic error:", str(diagnostic_error))

    st.exception(error)
    st.stop()

# Import dependency utama lainnya.
try:
    import numpy as np
    import pandas as pd
    import tensorflow as tf

    from pytorch_tabnet.tab_model import TabNetClassifier
