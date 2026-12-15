import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
    r2_score,
    mean_absolute_error,
    mean_squared_error,
)

# ==========================================
# KONFIGURASI HALAMAN (SIDEBAR DIHILANGKAN)
# ==========================================
st.set_page_config(
    page_title="Multi-Model Machine Learning App",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# CSS untuk menyembunyikan sidebar & tombol kontrolnya sepenuhnya
st.markdown(
    """
    <style>
        [data-testid="collapsedControl"] {
            display: none;
        }
        section[data-testid="stSidebar"] {
            display: none;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Inisialisasi state navigasi halaman
if "page" not in st.session_state:
    st.session_state.page = "beranda"


def pindah_halaman(nama_halaman):
    st.session_state.page = nama_halaman


# ==========================================
# FUNGSI LOAD DATA & TRAINING MODEL (CACHED)
# ==========================================
@st.cache_data
def load_iris():
    return pd.read_csv("Iris.csv")


@st.cache_data
def load_harga_rumah():
    return pd.read_excel("HargaRumah.xlsx")


@st.cache_resource
def train_knn(k=5):
    df = load_iris()
    X = df.drop(columns=["class"])
    y = df["class"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=21
    )
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    return model, scaler, X_train, X_test, y_train, y_test, y_pred


@st.cache_resource
def train_nb():
    df = load_iris()
    X = df.drop(columns=["class"])
    y = df["class"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=21
    )
    model = GaussianNB()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, X_train, X_test, y_train, y_test, y_pred


@st.cache_resource
def train_lr():
    df = load_harga_rumah()
    X = df.drop(columns=["harga_juta"])
    y = df["harga_juta"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, X_train, X_test, y_train, y_test, y_pred


# ==========================================
# HEADER NAVIGASI ATAS (TOP NAVBAR)
# ==========================================
nav_cols = st.columns([5, 1.3, 1.3])
with nav_cols[1]:
    if st.button("🏠 Beranda", use_container_width=True):
        pindah_halaman("beranda")
        st.rerun()
with nav_cols[2]:
    if st.button("ℹ️ About Us", use_container_width=True):
        pindah_halaman("about")
        st.rerun()


# ==========================================
# HALAMAN 0: BERANDA (3 PILIHAN MENU UTAMA)
# ==========================================
if st.session_state.page == "beranda":
    st.title("🤖 Portal Aplikasi Machine Learning")
    st.write(
        "Silakan pilih salah satu dari **3 metode pemodelan** di bawah ini untuk melihat eksplorasi dataset, evaluasi performa model, serta melakukan prediksi data baru secara interaktif."
    )
    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        with st.container(border=True):
            st.subheader("1️⃣ K-Nearest Neighbors")
            st.markdown("**Tipe:** Klasifikasi (*Supervised*)")
            st.markdown("**Dataset:** `Iris.csv` (150 data, 4 fitur)")
            st.write(
                "Mengklasifikasikan spesies bunga Iris berdasarkan kemiripan jarak tetangga terdekat (*Euclidean Distance*) dengan normalisasi `MinMaxScaler`."
            )
            if st.button("Buka Model KNN ➡️", use_container_width=True, type="primary"):
                pindah_halaman("knn")
                st.rerun()

    with col2:
        with st.container(border=True):
            st.subheader("2️⃣ Gaussian Naive Bayes")
            st.markdown("**Tipe:** Klasifikasi (*Probabilistik*)")
            st.markdown("**Dataset:** `Iris.csv` (150 data, 4 fitur)")
            st.write(
                "Mengklasifikasikan spesies bunga Iris menggunakan pendekatan probabilitas Teorema Bayes dengan distribusi Gaussian."
            )
            if st.button("Buka Model Naive Bayes ➡️", use_container_width=True, type="primary"):
                pindah_halaman("nb")
                st.rerun()

    with col3:
        with st.container(border=True):
            st.subheader("3️⃣ Linear Regression")
            st.markdown("**Tipe:** Regresi (*Prediksi Numerik*)")
            st.markdown("**Dataset:** `HargaRumah.xlsx` (1.500 data, 5 fitur)")
            st.write(
                "Memprediksi estimasi harga rumah (dalam juta rupiah) berdasarkan luas bangunan, kamar, usia, dan jarak ke pusat kota."
            )
            if st.button("Buka Model Linear Regression ➡️", use_container_width=True, type="primary"):
                pindah_halaman("lr")
                st.rerun()

    # Ringkasan About Us di bagian bawah Beranda
    st.divider()
    with st.container(border=True):
        st.subheader("About Us")
        st.write(
            "Aplikasi web ini dikembangkan oleh **Kelompok B4** — *Program Studi Teknik Informatika, Universitas Nusantara PGRI Kediri*."
        )
        if st.button("Lihat Detail About Us ➡️"):
            pindah_halaman("about")
            st.rerun()


# ==========================================
# HALAMAN ABOUT US
# ==========================================
elif st.session_state.page == "about":
    st.button("⬅️ Kembali ke Beranda", on_click=pindah_halaman, args=("beranda",))
    st.title("About Us")
    st.write(
        "Aplikasi web ini dikembangkan sebagai implementasi tiga model *Machine Learning* "
        "untuk menyelesaikan permasalahan klasifikasi tiga spesies bunga Iris (*Iris-setosa*, "
        "*Iris-versicolor*, dan *Iris-virginica*) serta prediksi harga properti rumah secara interaktif."
    )

    st.subheader("Spesifikasi Model & Dataset")
    st.markdown("""
- **Algoritma Klasifikasi 1:** K-Nearest Neighbors (KNN) dengan metrik jarak *Euclidean* dan normalisasi fitur menggunakan `MinMaxScaler`.
- **Algoritma Klasifikasi 2:** Gaussian Naive Bayes (`GaussianNB`) berbasis probabilitas distribusi normal.
- **Algoritma Regresi:** Multiple Linear Regression untuk estimasi harga rumah.
- **Dataset:**
  - *Iris Dataset* (`Iris.csv` — 150 sampel, rasio pembagian 80% data latih dan 20% data uji dengan `random_state=21`).
  - *Dataset Harga Rumah* (`HargaRumah.xlsx` — 1.500 sampel, rasio pembagian 80% data latih dan 20% data uji dengan `random_state=42`).
- **Teknologi:** Python, Scikit-Learn, Pandas, NumPy, Matplotlib, dan Streamlit.
    """)

    st.subheader("Tim Pengembang — Kelompok B4")
    st.markdown("""
- **Bryan Eka Hardiansyah**
- **Citra Mayang Sari**
- **M. Fahmi Dzul Fikar**

    *Program Studi Teknik Informatika — Universitas Nusantara PGRI Kediri*
    """)


# ==========================================
# HALAMAN 1: K-NEAREST NEIGHBORS (IRIS)
# ==========================================
elif st.session_state.page == "knn":
    st.button("⬅️ Kembali ke Beranda", on_click=pindah_halaman, args=("beranda",))
    st.title("🌸 Klasifikasi Bunga Iris — K-Nearest Neighbors (KNN)")

    k_val = st.slider("Pilih Nilai Tetangga (K):", min_value=1, max_value=15, value=5, step=2)
    df_iris = load_iris()
    model_knn, scaler_knn, X_train, X_test, y_train, y_test, y_pred = train_knn(k=k_val)

    tab1, tab2, tab3 = st.tabs(["🔮 Prediksi Data Baru", "📊 Evaluasi Model", "📁 Eksplorasi Dataset"])

    with tab1:
        st.subheader("Masukkan Ukuran Bunga (cm)")
        c1, c2 = st.columns(2)
        sepal_length = c1.number_input("Sepal Length (cm)", 0.1, 10.0, 5.1, 0.1)
        sepal_width = c1.number_input("Sepal Width (cm)", 0.1, 10.0, 3.5, 0.1)
        petal_length = c2.number_input("Petal Length (cm)", 0.1, 10.0, 1.4, 0.1)
        petal_width = c2.number_input("Petal Width (cm)", 0.1, 10.0, 0.2, 0.1)

        if st.button("Prediksi Spesies (KNN)", type="primary"):
            data_baru = pd.DataFrame(
                [[sepal_length, sepal_width, petal_length, petal_width]],
                columns=X_train.columns,
            )
            data_baru_scaled = scaler_knn.transform(data_baru)
            hasil = model_knn.predict(data_baru_scaled)[0]
            proba = model_knn.predict_proba(data_baru_scaled)[0]
            st.success(f"Hasil Prediksi KNN (K={k_val}): **{hasil}**")
            st.bar_chart(pd.Series(proba, index=model_knn.classes_))

    with tab2:
        acc = accuracy_score(y_test, y_pred)
        st.metric("Test Accuracy (80:20 Split, MinMaxScaler, random_state=21)", f"{acc * 100:.2f}%")

        col_rep, col_cm = st.columns(2)
        with col_rep:
            st.markdown("**Classification Report**")
            report_df = pd.DataFrame(
                classification_report(y_test, y_pred, output_dict=True)
            ).transpose()
            st.dataframe(report_df.style.format("{:.2f}"))

        with col_cm:
            st.markdown("**Confusion Matrix**")
            fig, ax = plt.subplots(figsize=(5, 4))
            ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, cmap="Blues")
            st.pyplot(fig)

    with tab3:
        st.dataframe(df_iris.head(10), use_container_width=True)
        st.write("**Statistik Deskriptif:**")
        st.dataframe(df_iris.describe(), use_container_width=True)


# ==========================================
# HALAMAN 2: GAUSSIAN NAIVE BAYES (IRIS)
# ==========================================
elif st.session_state.page == "nb":
    st.button("⬅️ Kembali ke Beranda", on_click=pindah_halaman, args=("beranda",))
    st.title("🌸 Klasifikasi Bunga Iris — Gaussian Naive Bayes")

    df_iris = load_iris()
    gau_nb, X_train, X_test, y_train, y_test, y_pred_gau = train_nb()

    tab1, tab2, tab3 = st.tabs(["🔮 Prediksi Data Baru", "📊 Evaluasi & Parameter", "📁 Eksplorasi Dataset"])

    with tab1:
        st.subheader("Masukkan Ukuran Bunga (cm)")
        c1, c2 = st.columns(2)
        sepal_length = c1.number_input("Sepal Length (cm)", 0.1, 10.0, 5.1, 0.1, key="nb_sl")
        sepal_width = c1.number_input("Sepal Width (cm)", 0.1, 10.0, 3.5, 0.1, key="nb_sw")
        petal_length = c2.number_input("Petal Length (cm)", 0.1, 10.0, 1.4, 0.1, key="nb_pl")
        petal_width = c2.number_input("Petal Width (cm)", 0.1, 10.0, 0.2, 0.1, key="nb_pw")

        if st.button("Prediksi Spesies (Gaussian NB)", type="primary"):
            data_baru = pd.DataFrame(
                [[sepal_length, sepal_width, petal_length, petal_width]],
                columns=X_train.columns,
            )
            pred_gau = gau_nb.predict(data_baru)[0]
            proba_gau = gau_nb.predict_proba(data_baru)[0]
            st.success(f"Hasil Prediksi Gaussian Naive Bayes: **{pred_gau}**")
            st.bar_chart(pd.Series(proba_gau, index=gau_nb.classes_))

    with tab2:
        acc = accuracy_score(y_test, y_pred_gau)
        st.metric("Test Accuracy (80:20 Split, random_state=21)", f"{acc * 100:.2f}%")

        col_rep, col_cm = st.columns(2)
        with col_rep:
            st.markdown("**Classification Report**")
            report_df = pd.DataFrame(
                classification_report(y_test, y_pred_gau, output_dict=True)
            ).transpose()
            st.dataframe(report_df.style.format("{:.2f}"))

        with col_cm:
            st.markdown("**Confusion Matrix**")
            fig, ax = plt.subplots(figsize=(5, 4))
            ConfusionMatrixDisplay.from_predictions(y_test, y_pred_gau, ax=ax, cmap="Greens")
            st.pyplot(fig)

        with st.expander("Lihat Parameter GaussianNB (Priors, Theta/Mean, Variance)"):
            st.json(
                {
                    "classes": gau_nb.classes_.tolist(),
                    "priors": gau_nb.class_prior_.tolist(),
                    "theta (mean)": gau_nb.theta_.tolist(),
                    "var (variance)": gau_nb.var_.tolist(),
                }
            )

    with tab3:
        st.dataframe(df_iris.head(10), use_container_width=True)
        st.write("**Distribusi Kelas:**")
        st.bar_chart(df_iris["class"].value_counts())


# ==========================================
# HALAMAN 3: LINEAR REGRESSION (HARGA RUMAH)
# ==========================================
elif st.session_state.page == "lr":
    st.button("⬅️ Kembali ke Beranda", on_click=pindah_halaman, args=("beranda",))
    st.title("🏠 Prediksi Harga Rumah — Multiple Linear Regression")

    df_rumah = load_harga_rumah()
    lr_model, X_train, X_test, y_train, y_test, y_pred_lr = train_lr()

    tab1, tab2, tab3 = st.tabs(["🔮 Prediksi Harga Rumah", "📊 Evaluasi & Koefisien", "📁 Eksplorasi Dataset"])

    with tab1:
        st.subheader("Masukkan Spesifikasi Properti")
        c1, c2, c3 = st.columns(3)
        luas_m2 = c1.number_input("Luas Bangunan (m²)", min_value=20, max_value=1000, value=120, step=5)
        kamar = c1.number_input("Jumlah Kamar Tidur", min_value=1, max_value=15, value=3, step=1)
        kamar_mandi = c2.number_input("Jumlah Kamar Mandi", min_value=1, max_value=10, value=2, step=1)
        usia_rumah = c2.number_input("Usia Rumah (tahun)", min_value=0, max_value=100, value=5, step=1)
        jarak_kota_km = c3.number_input("Jarak ke Pusat Kota (km)", min_value=0.0, max_value=100.0, value=8.5, step=0.5)

        if st.button("Hitung Estimasi Harga", type="primary"):
            input_rumah = pd.DataFrame(
                [[luas_m2, kamar, kamar_mandi, usia_rumah, jarak_kota_km]],
                columns=X_train.columns,
            )
            prediksi_harga = lr_model.predict(input_rumah)[0]
            st.success(f"Estimasi Harga Rumah: **Rp {prediksi_harga:,.2f} Juta** (≈ Rp {prediksi_harga * 1_000_000:,.0f})")

    with tab2:
        r2 = r2_score(y_test, y_pred_lr)
        mae = mean_absolute_error(y_test, y_pred_lr)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred_lr))

        m1, m2, m3 = st.columns(3)
        m1.metric("R² Score", f"{r2:.4f}")
        m2.metric("MAE (Mean Absolute Error)", f"{mae:.2f} Juta")
        m3.metric("RMSE (Root Mean Squared Error)", f"{rmse:.2f} Juta")

        col_coef, col_plot = st.columns(2)
        with col_coef:
            st.markdown("**Koefisien Regresi (Bobot Tiap Fitur)**")
            coef_df = pd.DataFrame(
                {
                    "Fitur": X_train.columns,
                    "Koefisien": lr_model.coef_,
                }
            )
            st.dataframe(coef_df, use_container_width=True)
            st.info(f"**Intercept ($b_0$):** `{lr_model.intercept_:.4f}`")

        with col_plot:
            st.markdown("**Aktual vs Prediksi (Data Uji)**")
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.scatter(y_test, y_pred_lr, alpha=0.5, color="teal")
            ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2)
            ax.set_xlabel("Harga Aktual (Juta)")
            ax.set_ylabel("Harga Prediksi (Juta)")
            st.pyplot(fig)

    with tab3:
        st.dataframe(df_rumah.head(10), use_container_width=True)
        st.write("**Statistik Deskriptif:**")
        st.dataframe(df_rumah.describe(), use_container_width=True)
