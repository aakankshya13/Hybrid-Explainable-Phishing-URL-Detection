"""Normalize collected feeds and optionally import an external labelled CSV."""
import argparse, glob
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "urls.csv"

def import_external(path, source):
    df = pd.read_csv(path)
    lower = {c.lower().strip(): c for c in df.columns}
    url_col = next((lower[k] for k in ["url", "website", "domain", "webpage"] if k in lower), None)
    label_col = next((lower[k] for k in ["label", "status", "class", "result"] if k in lower), None)
    if not url_col or not label_col:
        raise ValueError(f"Could not identify URL and label columns. Found: {list(df.columns)}")
    def map_label(v):
        s = str(v).strip().lower()
        if s in {"1", "phishing", "phish", "malicious", "bad"}: return 1
        if s in {"0", "legitimate", "benign", "safe", "good"}: return 0
        try:
            n = int(float(s))
            return n if n in (0, 1) else None
        except Exception:
            return None
    out = pd.DataFrame({
        "url": df[url_col].astype(str),
        "label": df[label_col].map(map_label),
        "source": source,
        "record_type": "external_benchmark",
        "label_quality": "external_dataset_label",
        "collected_at": pd.Timestamp.utcnow().isoformat()
    })
    out = out.dropna(subset=["label"])
    out["label"] = out["label"].astype(int)
    RAW.mkdir(parents=True, exist_ok=True)
    dest = RAW / f"{source}_import.csv"
    out.to_csv(dest, index=False)
    print(f"Imported {len(out)} labelled rows to {dest}")

def build():
    paths = glob.glob(str(RAW / "*.csv"))
    if not paths:
        raise SystemExit("No raw CSV files found. Run python -m src.collect first.")
    frames = []
    for p in paths:
        try:
            d = pd.read_csv(p)
            if {"url", "label", "source"}.issubset(d.columns):
                frames.append(d)
        except Exception as e:
            print(f"[skip] {p}: {e}")
    if not frames:
        raise SystemExit("No compatible raw datasets found.")
    df = pd.concat(frames, ignore_index=True)
    df["url"] = df["url"].astype(str).str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df[df["label"].isin([0, 1])].copy()
    df["label"] = df["label"].astype(int)
    df = df[df["url"].str.match(r"(?i)^https?://", na=False)]
    # Retain provenance and remove exact duplicate URLs, preferring stronger label quality.
    quality_rank = {"feed_verified": 0, "external_dataset_label": 1, "feed_reported": 2,
                    "feed_reported_malicious_not_phishing_specific": 3, "weak_benign_proxy": 9}
    df["_q"] = df["label_quality"].map(quality_rank).fillna(8)
    df = df.sort_values("_q").drop_duplicates("url", keep="first").drop(columns="_q")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df)} rows to {OUT}")
    print("Label-quality counts:")
    print(df["label_quality"].value_counts().to_string())

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    p.add_argument("--import-csv")
    p.add_argument("--source", default="external")
    a = p.parse_args()
    if a.import_csv: import_external(a.import_csv, a.source)
    if a.build or not a.import_csv: build()

if __name__ == "__main__":
    main()
