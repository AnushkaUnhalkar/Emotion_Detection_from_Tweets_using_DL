import numpy as np
import pandas as pd
import pickle
import os

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping

from src.preprocess_multilabel import clean_tweet
from src.lstm_multilabel_attention import build_multilabel_model

DATA_PATH = "data/emotion_multilabel_cleaned.csv"
MODEL_DIR = "saved_model"

MAX_LEN = 50
VOCAB_SIZE = 10000
LABELS = ['anger','fear','joy','love','sadness','surprise']

os.makedirs(MODEL_DIR, exist_ok=True)

# Load data
df = pd.read_csv(DATA_PATH)
df["clean_text"] = df["text"].apply(clean_tweet)

X = df["clean_text"].values
y = df[LABELS].values

# Tokenizer
tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
tokenizer.fit_on_texts(X)

X_seq = pad_sequences(
    tokenizer.texts_to_sequences(X),
    maxlen=MAX_LEN
)

# Model
model = build_multilabel_model(
    vocab_size=VOCAB_SIZE,
    max_len=MAX_LEN,
    num_labels=len(LABELS)
)

# Train
model.fit(
    X_seq,
    y,
    epochs=10,
    batch_size=32,
    validation_split=0.2,
    callbacks=[EarlyStopping(patience=2, restore_best_weights=True)]
)

# Save model & tokenizer
model.save(f"{MODEL_DIR}/multilabel_lstm.h5")

with open(f"{MODEL_DIR}/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("✅ Model and tokenizer saved")
