import os
import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from src.preprocess_multilabel import clean_tweet

LABELS = ['anger','fear','joy','love','sadness','surprise']
MAX_LEN = 50

st.set_page_config(page_title="Emotion Detector", layout="centered")

@st.cache_resource
def load_assets():
    if not os.path.exists("saved_model/multilabel_lstm.h5"):
        st.error("❌ Model not found. Please train the model first.")
        st.stop()

    model = load_model("saved_model/multilabel_lstm.h5")
    tokenizer = pickle.load(open("saved_model/tokenizer.pkl", "rb"))
    return model, tokenizer

model, tokenizer = load_assets()

st.title("🧠 Multi-Label Emotion Detector")
st.write("Detect **multiple emotions** from a single text input")

text = st.text_area("Enter text")

if st.button("Predict"):
    if text.strip() == "":
        st.warning("Please enter some text")
    else:
        clean = clean_tweet(text)
        seq = pad_sequences(
            tokenizer.texts_to_sequences([clean]),
            maxlen=MAX_LEN
        )

        preds = model.predict(seq)[0]

        st.subheader("Detected Emotions")
        for label, score in zip(LABELS, preds):
            st.progress(float(score))
            st.write(f"**{label}** : {score:.2f}")
