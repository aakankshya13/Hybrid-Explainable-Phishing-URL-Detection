
import pandas as pd
from pathlib import Path

source = Path(
    "data/external/phiusiil/PhiUSIIL_Phishing_URL_Dataset.csv"
)

output = Path("data/raw/phiusiil_import.csv")

print("Loading PhiUSIIL dataset...")

df = pd.read_csv(source)

# Verify required columns
required = {"URL", "label"}
if not required.issubset(df.columns):
    raise ValueError(f"Missing columns: {required - set(df.columns)}")

# Original PhiUSIIL:
# 1 = Legitimate
# 0 = Phishing
#
# Our project:
# 1 = Phishing
# 0 = Legitimate

df = df[["URL", "label"]].copy()
df = df.rename(columns={"URL": "url"})

df["label"] = 1 - df["label"]

df["source"] = "phiusiil"
df["record_type"] = "external_benchmark"
df["label_quality"] = "external_dataset_label"
df["collected_at"] = pd.Timestamp.now(tz="UTC").isoformat()

df = df.dropna(subset=["url", "label"])
df = df.drop_duplicates(subset=["url"])

output.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output, index=False)

print("\nIMPORT SUCCESSFUL")
print("Total records:", len(df))
print("\nProject label distribution:")
print("1 = Phishing")
print("0 = Legitimate")
print(df["label"].value_counts().sort_index())
print("\nSaved to:", output)
