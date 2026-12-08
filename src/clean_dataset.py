
"""Create a cleaned benchmark without conflicting normalized URL labels."""

from pathlib import Path

import pandas as pd

from src.audit_duplicates import normalize_url
from src.train import DATA, ROOT

OUTPUT = ROOT / "data" / "processed" / "urls_clean.csv"


def main():
    print("Loading original combined dataset...")

    df = pd.read_csv(DATA)

    print("Original records:", len(df))

    # Identify conflicting normalized URL groups in PhiUSIIL.
    phi = df[df["source"] == "phiusiil"].copy()

    phi["normalized"] = phi["url"].map(normalize_url)

    conflicts = (
        phi.groupby("normalized")["label"]
        .nunique()
    )

    conflicting_keys = set(
        conflicts[conflicts > 1].index
    )

    print("Conflicting normalized URL groups:", len(conflicting_keys))

    # Remove only affected PhiUSIIL records.
    remove_mask = (
        (df["source"] == "phiusiil")
        & df["url"].map(normalize_url).isin(conflicting_keys)
    )

    removed = int(remove_mask.sum())

    clean = df.loc[~remove_mask].copy()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(OUTPUT, index=False)

    print("\n========== CLEANING SUMMARY ==========")
    print("Original records:", len(df))
    print("Removed ambiguous records:", removed)
    print("Cleaned records:", len(clean))
    print("\nCleaned source counts:")
    print(clean["source"].value_counts())
    print("\nCleaned label counts:")
    print(clean["label"].value_counts().sort_index())
    print("\nSaved cleaned dataset to:")
    print(OUTPUT)


if __name__ == "__main__":
    main()
