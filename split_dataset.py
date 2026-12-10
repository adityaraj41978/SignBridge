import pandas as pd

df = pd.read_csv("isl500_index.csv")

test_signers = ["User013", "User014", "User015"]
val_signers = ["User011", "User012"]

train = df[~df.signer.isin(test_signers + val_signers)]
val = df[df.signer.isin(val_signers)]
test = df[df.signer.isin(test_signers)]

train.to_csv("train.csv", index=False)
val.to_csv("validation.csv", index=False)
test.to_csv("test.csv", index=False)

print("Training:", len(train), "videos")
print("Validation:", len(val), "videos")
print("Testing:", len(test), "videos")