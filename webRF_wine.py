import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Klasifikasi Kualitas Red Wine — Random Forest",
    page_icon="🍷",
    layout="wide",
)

MODEL_PATH = "RF_wine_pickle"
DATA_PATH = "winequality-red.csv"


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

model = None
model_error = None
if os.path.exists(MODEL_PATH) and os.path.isfile(MODEL_PATH):
    try:
        model = load_model(MODEL_PATH)
    except Exception as e:
        model_error = str(e)
else:
    model_error = f"File model '{MODEL_PATH}' tidak ditemukan."

# --- SIDEBAR ---
with st.sidebar:
    st.header("🍷 Tentang Aplikasi")
    st.write(
        "Aplikasi klasifikasi kualitas **Red Wine** menggunakan algoritma "
        "**Random Forest Classifier** berdasarkan 11 parameter fisikokimia."
    )
    if df is not None:
        st.metric("Total Sampel Dataset", f"{df.shape[0]} baris")
        st.metric("Jumlah Fitur Input", f"{df.shape[1] - 1} parameter")

    st.divider()
    st.subheader("👥 Identitas Kelompok 7")
    st.markdown(
        """
        - **Egidius Efendi Giawa** (241011402653)
        - **Firma Naelun Tazila** (241011400716)
        - **Muhammad Ferdi Rizqi Soleh Hansyah** (241011401256)
                """
    )

# --- HEADER UTAMA ---
st.title("🍷 Klasifikasi Kualitas Red Wine — Random Forest")
st.caption(
    "Masukkan parameter kimia sampel red wine untuk memprediksi skor kualitas serta melihat probabilitas klasifikasi model."
)

if model_error:
    st.warning(f"Gagal memuat file model `{MODEL_PATH}`: {model_error}")

tab1, tab2 = st.tabs(["🔮 Prediksi Kualitas Wine", "📊 Eksplorasi Dataset"])

# --- TAB 1: PREDIKSI ---
with tab1:
    st.subheader("Parameter Kimia Sampel Wine")

    col1, col2, col3 = st.columns(3)

    with col1:
        fixed_acidity = st.number_input("Fixed Acidity", min_value=0.0, max_value=20.0, value=7.9, step=0.1)
        residual_sugar = st.number_input("Residual Sugar", min_value=0.0, max_value=20.0, value=2.2, step=0.1)
        total_sulfur_dioxide = st.number_input("Total Sulfur Dioxide", min_value=0.0, max_value=350.0, value=38.0, step=1.0)
        sulphates = st.number_input("Sulphates", min_value=0.0, max_value=3.0, value=0.62, step=0.01)

    with col2:
        volatile_acidity = st.number_input("Volatile Acidity", min_value=0.0, max_value=2.5, value=0.52, step=0.01)
        chlorides = st.number_input("Chlorides", min_value=0.0, max_value=1.0, value=0.08, step=0.005, format="%.3f")
        density = st.number_input("Density", min_value=0.9800, max_value=1.0100, value=0.9968, step=0.0001, format="%.4f")
        alcohol = st.number_input("Alcohol (%)", min_value=5.0, max_value=20.0, value=10.2, step=0.1)

    with col3:
        citric_acid = st.number_input("Citric Acid", min_value=0.0, max_value=1.5, value=0.26, step=0.01)
        free_sulfur_dioxide = st.number_input("Free Sulfur Dioxide", min_value=0.0, max_value=100.0, value=14.0, step=1.0)
        pH = st.number_input("pH", min_value=2.0, max_value=5.0, value=3.31, step=0.01)

    predict_btn = st.button("🔍 Prediksi Kualitas", type="primary", use_container_width=True)

    if predict_btn:
        if model is None:
            st.error("Model belum tersedia sehingga prediksi tidak dapat dijalankan.")
        else:
            try:
                input_data = pd.DataFrame(
                    [
                        {
                            "fixed acidity": fixed_acidity,
                            "volatile acidity": volatile_acidity,
                            "citric acid": citric_acid,
                            "residual sugar": residual_sugar,
                            "chlorides": chlorides,
                            "free sulfur dioxide": free_sulfur_dioxide,
                            "total sulfur dioxide": total_sulfur_dioxide,
                            "density": density,
                            "pH": pH,
                            "sulphates": sulphates,
                            "alcohol": alcohol,
                        }
                    ]
                )

                pred_score = int(model.predict(input_data)[0])

                if pred_score >= 7:
                    kategori = "Kualitas Tinggi (Bagus)"
                elif pred_score >= 5:
                    kategori = "Kualitas Sedang (Standar)"
                else:
                    kategori = "Kualitas Rendah"

                st.divider()
                st.subheader("Hasil Klasifikasi Model")

                res_col1, res_col2 = st.columns(2)
                with res_col1:
                    st.metric("Prediksi Skor Kualitas", f"{pred_score} / 10")
                with res_col2:
                    st.metric("Kategori Mutu", kategori)

                if hasattr(model, "predict_proba") and hasattr(model, "classes_"):
                    proba = model.predict_proba(input_data)[0]
                    proba_df = pd.DataFrame(
                        {
                            "Skor Kualitas": [str(c) for c in model.classes_],
                            "Probabilitas (%)": np.round(proba * 100, 2),
                        }
                    )
                    st.write("**Distribusi Probabilitas Prediksi Tiap Skor:**")
                    st.bar_chart(proba_df.set_index("Skor Kualitas"))

                with st.expander("Lihat Ringkasan Data Input"):
                    st.dataframe(input_data, use_container_width=True, hide_index=True)

            except Exception as e:
                st.error(f"Terjadi kesalahan saat melakukan prediksi: {e}")

# --- TAB 2: EKSPLORASI DATASET ---
with tab2:
    st.subheader("Eksplorasi Dataset `winequality-red.csv`")
    if df is not None:
        m1, m2, m3 = st.columns(3)
        m1.metric("Jumlah Baris", df.shape[0])
        m2.metric("Jumlah Kolom", df.shape[1])
        if "quality" in df.columns:
            m3.metric("Rentang Skor Quality", f"{int(df['quality'].min())} - {int(df['quality'].max())}")

        if "quality" in df.columns:
            selected_scores = st.multiselect(
                "Filter berdasarkan skor kualitas:",
                options=sorted(df["quality"].unique().tolist()),
                default=sorted(df["quality"].unique().tolist()),
            )
            filtered_df = df[df["quality"].isin(selected_scores)] if selected_scores else df
        else:
            filtered_df = df

        st.dataframe(filtered_df.head(25), use_container_width=True)

        if "quality" in df.columns:
            st.write("**Distribusi Jumlah Sampel per Skor Kualitas (`quality`):**")
            st.bar_chart(df["quality"].value_counts().sort_index())

        with st.expander("Statistik Deskriptif Dataset"):
            st.dataframe(df.describe().T, use_container_width=True)
    else:
        st.info("File `winequality-red.csv` belum ditemukan di folder proyek.")

st.divider()
st.caption("Kelompok 7 — Klasifikasi Kualitas Red Wine Menggunakan Random Forest")
