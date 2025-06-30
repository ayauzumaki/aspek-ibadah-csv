import os
import re
import string
import gdown
import streamlit as st
import torch
import pandas as pd
from transformers import BertTokenizer, BertConfig, BertForSequenceClassification

# ===================== MODEL URL =====================
# Model Aspek
ASPEK_FOLDER = "ibadah_model"
ASPEK_MODEL_FILES = {
    "config.json": "https://drive.google.com/uc?id=1wX0sCuyR6-kqCqkPCo0IK_QXZjhaSCRh",
    "best_model.pt": "https://drive.google.com/uc?id=1zShP3WRtLR4aAN1jiwobmDshyBfOquir",
    "vocab.txt": "https://drive.google.com/uc?id=175Lmoap3OfsvtQhGC5xVBfeV9_rCgjMP",
    "special_tokens_map.json": "https://drive.google.com/uc?id=1DxIDlm0RGp5Bow70Rm-77jI2nfG5dl7K",
    "tokenizer_config.json": "https://drive.google.com/uc?id=1uctQlgdVd-Q4u9b4beTOK_pW1LrLbk49"
}

# Model Sentimen
SENTIMEN_FOLDER = "sentimen_ibadah_model"
SENTIMEN_MODEL_FILES = {
    "config.json": "https://drive.google.com/uc?id=18akYv3ut7LyhpC8wCCEtlPJ9fgKmt7F6",
    "best_model.pt": "https://drive.google.com/uc?id=1sja58fV0LbB6iKk7eAoqijcBxd3CJCBy",
    "vocab.txt": "https://drive.google.com/uc?id=1POUqo4sQDxXmTsZe4bWFWwBV16cWoyvN",
    "special_tokens_map.json": "https://drive.google.com/uc?id=18mjz3J7rxO4f1wtKmj2BtlIRPVELZEQP",
    "tokenizer_config.json": "https://drive.google.com/uc?id=1Fuj2T7mqUhVjDGQ-ZO06zMZ9lP5I_H2F"
}

KAMUS_CSV_URL = "https://drive.google.com/uc?id=1fGWZu5qVYJa-pv078spaLE4urs5zDDPV"
KAMUS_PATH = "kamus.csv"

# ===================== FUNGSI BANTUAN =====================
def download_model(model_folder, model_files):
    if not os.path.exists(model_folder):
        os.makedirs(model_folder)
    for filename, url in model_files.items():
        path = os.path.join(model_folder, "pytorch_model.bin" if filename == "best_model.pt" else filename)
        if not os.path.exists(path):
            with st.spinner(f"Mengunduh {filename}..."):
                gdown.download(url, path, quiet=False)

def download_kamus():
    if not os.path.exists(KAMUS_PATH):
        with st.spinner("Mengunduh kamus slang..."):
            gdown.download(KAMUS_CSV_URL, KAMUS_PATH, quiet=False)

@st.cache_resource(show_spinner=True)
def load_tokenizer(folder):
    return BertTokenizer.from_pretrained(folder)

@st.cache_resource(show_spinner=True)
def load_model(folder):
    config = BertConfig.from_pretrained(folder)
    model = BertForSequenceClassification.from_pretrained(folder, config=config)
    model.eval()
    return model

@st.cache_resource
def load_kamus():
    df = pd.read_csv(KAMUS_PATH)
    return dict(zip(df['slang'], df['formal']))

def preprocess(text, kamus_slang):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|@\S+|#\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = ' '.join([kamus_slang.get(word, word) for word in text.split()])
    return text.strip()

# ===================== APLIKASI STREAMLIT =====================
def main():
    st.set_page_config(page_title="Prediksi Aspek dan Sentimen", layout="wide")
    st.title("🕋 Prediksi Aspek & Sentimen - Layanan Ibadah Haji")

    download_model(ASPEK_FOLDER, ASPEK_MODEL_FILES)
    download_model(SENTIMEN_FOLDER, SENTIMEN_MODEL_FILES)
    download_kamus()

    kamus_slang = load_kamus()

    tokenizer_aspek = load_tokenizer(ASPEK_FOLDER)
    model_aspek = load_model(ASPEK_FOLDER)

    tokenizer_sentimen = load_tokenizer(SENTIMEN_FOLDER)
    model_sentimen = load_model(SENTIMEN_FOLDER)

    text = st.text_area("Masukkan teks ulasan atau komentar:", height=150)

    if st.button("Prediksi Aspek & Sentimen"):
        if not text.strip():
            st.warning("Masukkan teks dulu ya!")
            return

        cleaned = preprocess(text, kamus_slang)

        # Prediksi Aspek
        inputs_aspek = tokenizer_aspek(cleaned, return_tensors="pt", padding=True, truncation=True, max_length=128)
        with torch.no_grad():
            output_aspek = model_aspek(**inputs_aspek)
        pred_aspek = torch.argmax(output_aspek.logits, dim=1).item()

        if pred_aspek == 1:
            st.success("✅ Teks ini **termasuk aspek ibadah.**")

            # Prediksi Sentimen jika aspek sesuai
            inputs_sentimen = tokenizer_sentimen(cleaned, return_tensors="pt", padding=True, truncation=True, max_length=128)
            with torch.no_grad():
                output_sentimen = model_sentimen(**inputs_sentimen)
            pred_sentimen = torch.argmax(output_sentimen.logits, dim=1).item()

            if pred_sentimen == 2:
                st.success("Sentimen terhadap ibadah: **Positif**")
            elif pred_sentimen == 0:
                st.error("Sentimen terhadap ibadah: **Negatif**")
            else:
                st.warning("Sentimen tidak terdeteksi dengan pasti.")
        else:
            st.warning("⛔ Teks ini **tidak termasuk aspek ibadah.**")

if __name__ == "__main__":
    main()
