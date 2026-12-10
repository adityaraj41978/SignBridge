import pandas as pd

df = pd.read_csv("accepted_index.csv")

# Keep only ISL500 recordings
df = df[df["source"] == "ISL500"].copy()

# Keep only rows with valid word and signer labels
df = df.dropna(subset=["word", "signer"])

# Save the clean index
df.to_csv("isl500_index.csv", index=False)

print("ISL500 index created!")
print("Total videos:", len(df))
print("Word classes:", df["word"].nunique())
print("Signers:", df["signer"].nunique())