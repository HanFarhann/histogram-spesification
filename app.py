import streamlit as st
import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, skew, kurtosis

# ===== Fungsi bantu =====
def shannon_entropy(image):
    hist, _ = np.histogram(image, bins=256, range=(0, 256))
    hist = hist / np.sum(hist)
    hist = hist[hist > 0]
    return -np.sum(hist * np.log2(hist))

def chi_square_manual(hist):
    expected = np.mean(hist)
    return np.sum((hist - expected) ** 2 / (expected + 1e-6))

# ===== Tampilan Utama =====
st.set_page_config(page_title="Analisis Citra & Matching", page_icon="📷", layout="centered")

st.title("📷 Analisis Citra dan Matching Nilai Statistik")
st.write("Aplikasi ini menghitung nilai **Pearson Correlation**, **Skewness**, **Kurtosis**, **Entropy**, dan **Chi-Square**, kemudian membandingkan dua citra.")

# ===== Upload Citra Pertama =====
st.header("1️⃣ Upload Citra Pertama")
img1_file = st.file_uploader("Pilih gambar pertama", type=["jpg", "jpeg", "png"], key="img1")

if img1_file:
    img1 = cv2.imdecode(np.frombuffer(img1_file.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
    st.image(img1, caption="Citra Pertama", use_container_width=True)

    img1_flat = img1.flatten().astype(float)

    # Hitung nilai-nilai statistik
    pearson_val = pearsonr(img1_flat, np.arange(len(img1_flat)))[0]
    skew_val = skew(img1_flat)
    kurtosis_val = kurtosis(img1_flat)
    entropy_val = shannon_entropy(img1)
    hist, _ = np.histogram(img1_flat, bins=256)
    chi2_val = chi_square_manual(hist)

    # Tampilkan hasil dalam tabel
    data1 = {
        "Parameter": ["Pearson Correlation", "Skewness", "Kurtosis", "Entropy", "Chi-Square"],
        "Nilai": [pearson_val, skew_val, kurtosis_val, entropy_val, chi2_val]
    }
    df1 = pd.DataFrame(data1)
    st.subheader("📊 Nilai Statistik Citra Pertama")
    st.dataframe(df1.style.format({"Nilai": "{:.4f}"}), use_container_width=True)

    # Histogram citra pertama
    fig1, ax1 = plt.subplots()
    ax1.hist(img1_flat, bins=50, color='blue')
    ax1.set_title("Histogram Citra Pertama")
    ax1.set_xlabel("Intensitas Piksel")
    ax1.set_ylabel("Frekuensi")
    st.pyplot(fig1)

# ===== Upload Citra Kedua =====
st.header("2️⃣ Upload Citra Kedua (Berbeda)")
img2_file = st.file_uploader("Pilih gambar kedua", type=["jpg", "jpeg", "png"], key="img2")

if img1_file and img2_file:
    img2 = cv2.imdecode(np.frombuffer(img2_file.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
    img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    st.image(img2, caption="Citra Kedua", use_container_width=True)

    img2_flat = img2.flatten().astype(float)

    # Histogram citra kedua
    fig2, ax2 = plt.subplots()
    ax2.hist(img2_flat, bins=50, color='orange')
    ax2.set_title("Histogram Citra Kedua")
    ax2.set_xlabel("Intensitas Piksel")
    ax2.set_ylabel("Frekuensi")
    st.pyplot(fig2)

    # ===== Matching Score (Korelasi) =====
    matching_score = cv2.matchTemplate(img1, img2, cv2.TM_CCOEFF_NORMED).max()

    # ===== Tampilan hasil =====
    st.subheader("🔍 Hasil Matching antara Dua Citra")
    st.metric(label="Matching Value", value=f"{matching_score:.4f}")

    if matching_score > 0.8:
        st.success("✅ Citra sangat mirip!")
    elif matching_score > 0.5:
        st.warning("⚠️ Citra agak mirip.")
    else:
        st.error("❌ Citra berbeda jauh.")

    # ===== Bandingkan secara visual =====
    st.subheader("🖼️ Perbandingan Visual")
    col1, col2 = st.columns(2)
    with col1:
        st.image(img1, caption="Citra 1", use_container_width=True)
    with col2:
        st.image(img2, caption="Citra 2", use_container_width=True)
