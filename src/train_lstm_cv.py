import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from src.preprocess_multilabel import clean_tweet
from src.lstm_multilabel_attention import build_multilabel_model

LABELS = ['anger','fear','joy','love','sadness','surprise']
MAX_LEN = 50
VOCAB_SIZE = 10000

df = pd.read_csv("data/emotion_multilabel.csv")
df["text"] = df["text"].apply(clean_tweet)

X_text = df["text"].values
y = df[LABELS].values

kf = KFold(n_splits=5, shuffle=True, random_state=42)

macro_f1_scores = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_text)):
    print(f"\n--- Fold {fold+1} ---")

    tokenizer = Tokenizer(num_words=VOCAB_SIZE)
    tokenizer.fit_on_texts(X_text[train_idx])

    X_train = pad_sequences(
        tokenizer.texts_to_sequences(X_text[train_idx]), maxlen=MAX_LEN
    )
    X_val = pad_sequences(
        tokenizer.texts_to_sequences(X_text[val_idx]), maxlen=MAX_LEN
    )

    model = build_multilabel_model(VOCAB_SIZE, MAX_LEN, len(LABELS))
    model.fit(X_train, y[train_idx], epochs=3, batch_size=32, verbose=0)

    preds = (model.predict(X_val) > 0.5).astype(int)
    f1 = f1_score(y[val_idx], preds, average="macro")
    macro_f1_scores.append(f1)

    print("Macro F1:", f1)

print("\nAverage Macro F1:", np.mean(macro_f1_scores))
