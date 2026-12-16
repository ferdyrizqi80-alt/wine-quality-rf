import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Kualitas Red Wine (Random Forest)",
    page_icon="🍷",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "RF_wine_pickle")
DATA_PATH = os.path.join(BASE_DIR, "winequality-red.csv")


@st.cache_resource
def load_model(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_data(path: str):
    if not os.path.exists(path):
        return None
    df_loaded = pd.read_csv(path, sep=None, engine="python")
    if df_loaded.shape[1] == 1:
        df_loaded = pd.read_csv(path, sep=";")
    return df_loaded

df = load_data(DATA_PATH)


st.title("🍷 Klasifikasi Kualitas Red Wine — Random Forest")
st.write(
    "Aplikasi ini memuat model **Random Forest** (`RF_wine_pickle`) untuk memprediksi skor kualitas *red wine* berdasarkan parameter kimia."
)

model = None
model_error = None

if os.path.exists(MODEL_PATH) and os.path.isfile(MODEL_PATH):
    try:
        model = load_model(MODEL_PATH)
    except Exception as e:
        model_error = f"Gagal memuat file model `RF_wine_pickle`: {e}"
else:
    model_error = (
        "File `RF_wine_pickle` belum ditemukan di folder proyek. "
        "Pastikan Anda sudah melatih dan menyimpan model ke file `RF_wine_pickle`."
    )

if model_error:
    st.warning(model_error)

feature_cols = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]

if df is not None and all(col in df.columns for col in feature_cols):
    defaults = {col: float(df[col].median()) for col in feature_cols}
    mins = {col: float(df[col].min()) for col in feature_cols}
    maxs = {col: float(df[col].max()) for col in feature_cols}
else:
    defaults = {
        "fixed acidity": 7.9,
        "volatile acidity": 0.52,
        "citric acid": 0.26,
        "residual sugar": 2.2,
        "chlorides": 0.079,
        "free sulfur dioxide": 14.0,
        "total sulfur dioxide": 38.0,
        "density": 0.99675,
        "pH": 3.31,
        "sulphates": 0.62,
        "alcohol": 10.2,
    }
    mins = {col: 0.0 for col in feature_cols}
    maxs = {col: 100.0 for col in feature_cols}
    mins["density"] = 0.9800
    maxs["density"] = 1.0200
    maxs["pH"] = 14.0

tab1, tab2 = st.tabs(["🔮 Prediksi Kualitas Wine", "📊 Eksplorasi Dataset"])

with tab1:
    st.subheader("Masukkan Parameter Kimia Wine")
    col1, col2, col3 = st.columns(3)
    inputs = {}

    for idx, col in enumerate(feature_cols):
        target_col = [col1, col2, col3][idx % 3]
        step = 0.0001 if col == "density" else (0.01 if col in ["volatile acidity", "citric acid", "chlorides", "pH", "sulphates", "alcohol"] else 0.1)
        min_val = float(mins[col])
        max_val = float(maxs[col])
        def_val = float(np.clip(defaults[col], min_val, max_val))
        with target_col:
            inputs[col] = st.number_input(
                label=col,
                min_value=min_val,
                max_value=max_val,
                value=def_val,
                step=step,
                format="%.4f" if col == "density" else ("%.2f" if step == 0.01 else "%.1f"),
            )

    if st.button("Prediksi Kualitas", type="primary"):
        if model is None:
            st.error("Model `RF_wine_pickle` belum siap digunakan.")
        else:
            input_df = pd.DataFrame([inputs], columns=feature_cols)
            try:
                if hasattr(model, "feature_names_in_"):
                    input_df = input_df[list(model.feature_names_in_)]
                pred = model.predict(input_df)[0]
                st.success(f"Hasil Prediksi Kualitas Wine: **{pred}**")
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(input_df)[0]
                    prob_df = pd.DataFrame(
                        {"Kelas Kualitas": model.classes_, "Probabilitas": probs}
                    )
                    st.dataframe(prob_df, use_container_width=True, hide_index=True)
            except Exception as e:
                st.error(f"Terjadi kesalahan saat melakukan prediksi: {e}")

with tab2:
    st.subheader("Cuplikan Dataset `winequality-red.csv`")
    if df is not None:
        st.write(f"Jumlah baris: **{df.shape[0]}** | Jumlah kolom: **{df.shape[1]}**")
        st.dataframe(df.head(20), use_container_width=True)
        if "quality" in df.columns:
            st.write("Distribusi Skor Kualitas (`quality`):")
            st.bar_chart(df["quality"].value_counts().sort_index())
    else:
        st.info("File `winequality-red.csv` belum ditemukan di folder proyek.")
    st.caption("Kelompok 7 : Nama : Egidius Efendi Giawa Nim : (241011402653), Nama : Firma Naelun Tazila Nim : (241011400716), Nama : Muhammad Ferdi Rizqi Soleh Hansyah Nim : (241011401256)")
