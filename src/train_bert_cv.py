import pandas as pd
import numpy as np
from transformers import BertTokenizer, TFBertForSequenceClassification
from sklearn.model_selection import KFold
from tensorflow.keras.optimizers import Adam

LABELS = ['anger','fear','joy','love','sadness','surprise']

df = pd.read_csv("data/emotion_multilabel.csv")

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

def encode(texts):
    return tokenizer(
        texts.tolist(),
        padding=True,
        truncation=True,
        max_length=64,
        return_tensors="tf"
    )

kf = KFold(n_splits=5, shuffle=True, random_state=42)

for fold, (train_idx, val_idx) in enumerate(kf.split(df)):
    print(f"\n--- BERT Fold {fold+1} ---")

    model = TFBertForSequenceClassification.from_pretrained(
        "bert-base-uncased",
        num_labels=len(LABELS),
        problem_type="multi_label_classification"
    )

    model.compile(
        optimizer=Adam(2e-5),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    X_train = encode(df.iloc[train_idx]["text"])
    y_train = df.iloc[train_idx][LABELS].values

    X_val = encode(df.iloc[val_idx]["text"])
    y_val = df.iloc[val_idx][LABELS].values

    model.fit(X_train, y_train, epochs=2, batch_size=16)
