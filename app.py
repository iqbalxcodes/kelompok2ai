import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# Set konfigurasi halaman
st.set_page_config(
    page_title="CIFAR-10 Image Classifier",
    page_icon="🖼️",
    layout="centered"
)

st.title("🖼️ CIFAR-10 Image Classifier")
st.write("Unggah gambar (misal: mobil, kucing, pesawat, dll.) untuk diklasifikasikan oleh model CNN.")

# Daftar 10 kelas pada dataset CIFAR-10
CLASS_NAMES = [
    'Airplane', 'Automobile', 'Bird', 'Cat', 'Deer',
    'Dog', 'Frog', 'Horse', 'Ship', 'Truck'
]

# Fungsi untuk memuat model (cached agar tidak direload ulang)
@st.cache_resource
def load_cifar_model():
    return tf.keras.models.load_model('cifar10_model.keras')

# Coba muat model
try:
    model = load_cifar_model()
    st.success("Model berhasil dimuat!")
except Exception as e:
    st.error("Gagal memuat file model. Pastikan file 'cifar10_model.keras' berada di folder yang sama dengan script ini.")
    st.stop()

# File Uploader
uploaded_file = st.file_uploader("Pilih gambar...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Buka gambar dan ubah format ke RGB
    image = Image.open(uploaded_file).convert('RGB')
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(image, caption="Gambar yang Diunggah", use_container_width=True)
    
    # Preprocessing: Resize ke 32x32 dan normalisasi (0 - 1)
    resized_img = image.resize((32, 32))
    img_array = np.array(resized_img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # Bentuk tensor: (1, 32, 32, 3)
    
    # Prediksi menggunakan model
    with st.spinner("Menganalisis gambar..."):
        predictions = model.predict(img_array)[0]
        predicted_class_idx = np.argmax(predictions)
        predicted_class = CLASS_NAMES[predicted_class_idx]
        confidence = predictions[predicted_class_idx] * 100
    
    with col2:
        st.subheader("Hasil Prediksi")
        st.metric(label="Kategori", value=predicted_class)
        st.metric(label="Tingkat Keyakinan", value=f"{confidence:.2f}%")
    
    # Visualisasi probabilitas 10 kelas
    st.subheader("Probabilitas Distribusi Kelas")
    prob_dict = {CLASS_NAMES[i]: float(predictions[i]) for i in range(10)}
    st.bar_chart(prob_dict)