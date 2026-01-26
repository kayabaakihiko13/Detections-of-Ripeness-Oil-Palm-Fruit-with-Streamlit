import streamlit as st
# local import
from utils import get_asset_path
st.sidebar.title("Navigation")
page = st.sidebar.radio(label="",options=["Streamlit App", 
                                          "Report Model Training",
                                          "About Programmer"])

# for show app
def show_app():
    from app_interface import run_detection_app
    run_detection_app()

# this section for repot model training
def show_report():
    st.markdown("<div class='title-box'><h2>Report Model Training</h2></div>",
                unsafe_allow_html=True)
    st.markdown("""
    <div class='box'>
        <p><b>Model</b>: YOLOv11 (Ultralytics)</p>
        <p><b>Dataset</b>: 2.500 gambar buah sawit dengan anotasi 7 kelas</p>
        <p><b>Kelas</b>: Matang, abnormal, kosong, mentah, setengah_matang, terlalu_matang, background</p>
        <p><b>Pelatihan</b>: 80 epoch, batch size 16, GPU RTX 4050 Mobile</p>
        <p><b>Evaluasi</b>:
            <ul>
                <li>mAP@0.5: <code>0.93</code></li>
                <li>Precision: <code>0.819</code></li>
                <li>Recall: <code>0.847</code></li>
            </ul>
        </p>
        <p><b>Pelatihan</b>: 100 epoch, batch size 16, RTX 4090</p>
    </div>
    """, unsafe_allow_html=True)
    # --- Confusion Matrix ---
    st.markdown("### 📊 Confusion Matrix")
    st.image(get_asset_path("images","confusion_matrix.png"), caption="Perbandingan prediksi vs label sebenarnya", use_column_width=True)
    # --- Training & Validation Metrics ---
    st.markdown("### 📈 Grafik Pelatihan & Validasi")
    col1, col2 = st.columns(2)
    with col1:
        st.image(get_asset_path("images","train_batch0.jpg"), caption="Loss selama pelatihan & validasi", use_column_width=True)
    
    with col2:
        st.image(get_asset_path("images","results.png"), caption="Precision, Recall, mAP selama pelatihan", use_column_width=True)

    # --- Penjelasan Singkat ---
    st.markdown("### 📝 Interpretasi Hasil")
    st.markdown("""
    <div class='box'>
        <ul>
            <li><b>Confusion Matrix</b>: Menunjukkan akurasi prediksi tiap kelas. Diagonal utama menunjukkan prediksi benar.</li>
            <li><b>Loss Turun Stabil</b>: Baik untuk train dan val → model tidak overfitting.</li>
            <li><b>Precision & Recall Naik</b>: Model belajar membedakan kelas dengan baik.</li>
            <li><b>mAP Meningkat</b>: Performa deteksi objek semakin baik seiring epoch.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

def show_about():
    st.markdown("<div class='title-box'> <h2> About Programmer </h2></div>",
                unsafe_allow_html=True)
    st.markdown("""
    <div>
        <p><b>Nama</b>: Iqbal Ramadhan Anniswa</p>
        <p><b>Teknologi</b>: Python, C++, OpenCV, ONNX Runtime, Streamlit</p>
        <p><b>Minat</b>: Pipeline Data engginer,sistem embedded vision</p>
    </div>            
    """,unsafe_allow_html=True)
# css global
def inject_global_css():
    st.markdown("""
    <style>
    .main { background-color: #0E1117; color: #FFFFFF; font-family: 'Arial'; }
        .title-box {
            text-align: center;
            background-color: #1E1E1E;
            border-radius: 15px;
            padding: 10px;
            margin-bottom: 20px;
            border: 1px solid #444;
        }
        .box {
            background-color: #1E1E1E;
            border: 1px solid #444;
            border-radius: 15px;
            padding: 15px;
            margin-bottom: 20px;
        }
    </style>
    """,
    unsafe_allow_html=True)
def main():
    inject_global_css()
    if page == "Streamlit App":
        show_app()
    elif page == "Report Model Training":
        show_report()
    elif page == "About Programmer":
        show_about()

# --- Jalankan Aplikasi ---
if __name__ == "__main__":
    main()