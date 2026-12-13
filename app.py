import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# Konfigurasi halaman
st.set_page_config(page_title="Klasifikasi Bunga Iris (KNN)", page_icon="🌸", layout="centered")

# Inisialisasi state halaman
if "page" not in st.session_state:
    st.session_state.page = "predict"

def go_to(page_name):
    st.session_state.page = page_name

# 1. Load dataset & latih model (di-cache agar tidak melatih ulang setiap klik)
@st.cache_resource
def load_and_train_model(k_neighbors):
    df = pd.read_csv("Iris.csv")
    X = df.drop(["class"], axis=1).to_numpy(dtype=float)
    y = df["class"].to_numpy(dtype=str)

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=21
    )

    model = KNeighborsClassifier(n_neighbors=k_neighbors, metric="euclidean")
    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)

    return model, scaler, accuracy, X_train, y_train

# --- BARIS TOMBOL NAVIGASI ---
nav_col1, nav_col2 = st.columns([4, 1.3])
with nav_col1:
    st.caption("Klasifikasi Spesies Iris • KNN")
with nav_col2:
    if st.session_state.page == "predict":
        st.button("About Us", on_click=go_to, args=("about",), use_container_width=True)
    else:
        st.button("← Kembali", on_click=go_to, args=("predict",), type="primary", use_container_width=True)

st.divider()

# ==========================================
# HALAMAN 1: PREDIKSI KLASIFIKASI
# ==========================================
if st.session_state.page == "predict":
    st.title("Klasifikasi Spesies Bunga Iris")
    st.caption("Model K-Nearest Neighbors (MinMaxScaler & Euclidean Distance)")

    # Pilih nilai K
    k_val = st.selectbox(
        "Pilih Nilai K (Tetangga Terdekat):",
        options=[1, 3, 5, 7],
        index=1  # Default K = 3
    )

    model, scaler, accuracy, X_train, y_train = load_and_train_model(k_val)
    st.info(f"Akurasi Model pada Data Uji (20%): **{accuracy * 100:.2f}%**")

    # Form Input Fitur
    with st.form("iris_form"):
        st.subheader("Masukkan Ukuran Morfologi Bunga (cm)")
        col1, col2 = st.columns(2)

        with col1:
            sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, max_value=15.0, value=5.1, step=0.1)
            petal_length = st.number_input("Petal Length (cm)", min_value=0.0, max_value=15.0, value=1.4, step=0.1)

        with col2:
            sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, max_value=15.0, value=3.5, step=0.1)
            petal_width = st.number_input("Petal Width (cm)", min_value=0.0, max_value=15.0, value=0.2, step=0.1)

        submitted = st.form_submit_button("Prediksi Spesies", type="primary", use_container_width=True)

    # Proses Prediksi
    if submitted:
        raw_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]], dtype=float)
        scaled_data = scaler.transform(raw_data)
        
        prediction = model.predict(scaled_data)[0]
        distances, indices = model.kneighbors(scaled_data)

        st.divider()
        st.subheader("Hasil Klasifikasi")
        
        if prediction == "Iris-setosa":
            st.success(f"Prediksi Spesies: **{prediction}**")
        elif prediction == "Iris-versicolor":
            st.warning(f"Prediksi Spesies: **{prediction}**")
        else:
            st.info(f"Prediksi Spesies: **{prediction}**")

        st.write(f"**Detail {k_val} Tetangga Terdekat (Euclidean Distance):**")
        neighbors_df = pd.DataFrame({
            "Peringkat": [f"#{i+1}" for i in range(k_val)],
            "Kelas": [str(y_train[idx]) for idx in indices[0]],
            "Jarak (Scaled)": [round(float(dist), 4) for dist in distances[0]]
        })
        st.dataframe(neighbors_df, hide_index=True, use_container_width=True)

# ==========================================
# HALAMAN 2: ABOUT US
# ==========================================
elif st.session_state.page == "about":
    st.title("About Us")
    st.write(
        "Aplikasi web ini dikembangkan sebagai implementasi model *Machine Learning* "
        "untuk mengklasifikasikan tiga spesies bunga Iris (*Iris-setosa*, *Iris-versicolor*, "
        "dan *Iris-virginica*) berdasarkan empat parameter morfologi kelopak dan mahkota bunga."
    )

    st.subheader("Spesifikasi Model & Dataset")
    st.markdown("""
    * **Algoritma:** K-Nearest Neighbors (KNN) dengan metrik jarak *Euclidean*.
    * **Preprocessing:** Normalisasi fitur menggunakan `MinMaxScaler`.
    * **Dataset:** Iris Dataset (150 sampel, rasio pembagian 80% data latih dan 20% data uji dengan `random_state=21`).
    * **Teknologi:** Python, Scikit-Learn, Pandas, dan Streamlit.
    """)

    st.subheader("Tim Pengembang — Kelompok B4")
    st.markdown("""
    * **Bryan Eka Hardiansyah**
    * **Citra Mayang Sari**
    * **M. Fahmi Dzul Fikar**
    
    *Program Studi Teknik Informatika — Universitas Nusantara PGRI Kediri*
    """)
