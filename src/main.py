import streamlit as st
import numpy as np
import cv2
import pandas as pd
import tempfile
import os
from collections import Counter
from typing import List
from detector import YOLOv11Detector

# --- Konfigurasi Dasar ---
MODEL_PATH = "model/best.onnx"
LABEL_PATH = "model/data.yaml"

# --- CSS Custom Layout ---
st.markdown("""
<style>
    .main {
        background-color: #0E1117;
        color: #FFFFFF;
        font-family: 'Arial';
    }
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
        padding: 10px;
        text-align: center;
    }
    .table-box {
        background-color: #1E1E1E;
        border-radius: 15px;
        border: 1px solid #444;
        padding: 15px;
    }
</style>
""", unsafe_allow_html=True)

# --- Judul ---
st.markdown("<div class='title-box'><h2>📘 Deteksi Kematangan Buah Sawit Menggunakan YOLOv11</h2></div>", unsafe_allow_html=True)

# --- Load Model ---
@st.cache_resource
def load_detector():
    return YOLOv11Detector(MODEL_PATH, LABEL_PATH)

detector = load_detector()

def make_table(class_ids: List[int]) -> pd.DataFrame:
    counter = Counter([detector.CLASSES[i] for i in class_ids])
    df = pd.DataFrame(counter.items(), columns=["Tingkat Kematangan", "Jumlah"])
    return df

# --- Pilih Mode ---
choice = st.radio("Pilih input:", ["🖼️ Gambar", "🎞️ Video"])

# --- Layout Gambar ---
if choice == "🖼️ Gambar":
    uploaded_file = st.file_uploader("Upload gambar", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, 1)
        
        # Simpan copy untuk "Gambar Asli"
        original_img = img.copy()

        # Deteksi
        boxes, scores, class_ids = detector.detect(img)

        for box, score, cls_id in zip(boxes, scores, class_ids):
            x1, y1, x2, y2 = box
            label = f"{detector.CLASSES[cls_id]} {score:.2f}"
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<div class='box'><h4>Gambar Asli</h4></div>", unsafe_allow_html=True)
            st.image(original_img, channels="BGR", use_column_width=True)
        with col2:
            st.markdown("<div class='box'><h4>Result</h4></div>", unsafe_allow_html=True)
            st.image(img, channels="BGR", use_column_width=True)

        # --- Tabel hasil ---
        df = make_table(class_ids)
        st.markdown("<div class='box'><h4>Hasil Deteksi</h4></div>", unsafe_allow_html=True)
        st.dataframe(df, use_container_width=True)

# --- Layout Video ---
elif choice == "🎞️ Video":
    uploaded_file = st.file_uploader("Upload video", type=["mp4", "avi", "mov"])
    if uploaded_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())

        cap = cv2.VideoCapture(tfile.name)
        out_path = tfile.name + "_out.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

        last_class_ids = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            boxes, scores, class_ids = detector.detect(frame)
            last_class_ids = class_ids
            for box, score, cls_id in zip(boxes, scores, class_ids):
                x1, y1, x2, y2 = box
                label = f"{detector.CLASSES[cls_id]} {score:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            out.write(frame)

        cap.release()
        out.release()

        st.markdown("<div class='box'><h4>Result Video</h4></div>", unsafe_allow_html=True)
        st.video(out_path)

        df = make_table(last_class_ids)
        st.markdown("<div class='box'><h4>Hasil Deteksi</h4></div>", unsafe_allow_html=True)
        st.dataframe(df, use_container_width=True)

        os.remove(tfile.name)
