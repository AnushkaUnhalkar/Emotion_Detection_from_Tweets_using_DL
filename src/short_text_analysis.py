import pandas as pd

df = pd.read_csv("data/emotion_multilabel.csv")
df["length"] = df["text"].apply(lambda x: len(x.split()))

short = df[df["length"] < 5]
long = df[df["length"] >= 5]

print("Short tweets count:", len(short))
print("Long tweets count:", len(long))
