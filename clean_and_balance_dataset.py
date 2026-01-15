import pandas as pd

DATA_PATH = "data/emotion_multilabel.csv"
OUTPUT_PATH = "data/emotion_multilabel_cleaned.csv"

EMOTION_COLS = ['anger','fear','joy','love','sadness','surprise']

# Load data
df = pd.read_csv(DATA_PATH)
print("Original size:", df.shape)

# Drop rows with empty text
df = df.dropna(subset=["text"])

# Remove rows with NO emotions
df = df[df[EMOTION_COLS].sum(axis=1) > 0]
print("After removing zero-emotion rows:", df.shape)

# Check emotion counts
print("\nEmotion counts before balancing:")
print(df[EMOTION_COLS].sum())

# Balance dataset (oversampling)
max_count = int(df[EMOTION_COLS].sum().max())
balanced = []

for emo in EMOTION_COLS:
    subset = df[df[emo] == 1]

    if len(subset) == 0:
        print(f"⚠ Skipping {emo} (no samples)")
        continue

    balanced.append(
        subset.sample(
            n=max_count,
            replace=True,
            random_state=42
        )
    )

balanced_df = pd.concat(balanced).sample(frac=1, random_state=42)

print("\nBalanced emotion counts:")
print(balanced_df[EMOTION_COLS].sum())

balanced_df.to_csv(OUTPUT_PATH, index=False)
print(f"\n✅ Cleaned & balanced dataset saved to: {OUTPUT_PATH}")
