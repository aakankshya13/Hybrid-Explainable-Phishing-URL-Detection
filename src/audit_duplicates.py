
"""Audit exact and normalized URL duplicates and domain separation."""

from urllib.parse import urlsplit, urlunsplit

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.train import DATA, get_domain


def normalize_url(url):
    """Conservatively normalize URL formatting."""
    try:
        parts = urlsplit(str(url).strip())

        scheme = parts.scheme.lower()
        hostname = (parts.hostname or "").lower()

        if not hostname:
            return str(url).strip().lower()

        port = parts.port

        if port == 80 and scheme == "http":
            port = None
        elif port == 443 and scheme == "https":
            port = None

        netloc = hostname
        if port is not None:
            netloc = f"{hostname}:{port}"

        path = parts.path.rstrip("/") or "/"

        return urlunsplit((
            scheme,
            netloc,
            path,
            parts.query,
            ""
        ))

    except Exception:
        return str(url).strip().lower()


def main():
    df = pd.read_csv(
        DATA,
        usecols=["url", "label", "source"]
    )

    df = df[df["source"] == "phiusiil"].copy()
    df = df.dropna(subset=["url", "label"])

    print("========== DATASET AUDIT ==========")
    print("PhiUSIIL records before exact deduplication:", len(df))

    exact_duplicates = df["url"].duplicated().sum()
    print("Exact duplicate URL rows:", exact_duplicates)

    df = df.drop_duplicates(subset=["url"]).copy()

    groups = df["url"].map(get_domain)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(df, df["label"], groups)
    )

    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()

    train["normalized"] = train["url"].map(normalize_url)
    test["normalized"] = test["url"].map(normalize_url)

    train_keys = set(train["normalized"])
    test_keys = set(test["normalized"])

    url_overlap = train_keys & test_keys

    train_domains = set(groups.iloc[train_idx])
    test_domains = set(groups.iloc[test_idx])

    domain_overlap = train_domains & test_domains

    print("\n========== SPLIT AUDIT ==========")
    print("Training records:", len(train))
    print("Holdout records:", len(test))
    print("Training domains:", len(train_domains))
    print("Holdout domains:", len(test_domains))

    print("\n========== DUPLICATE AUDIT ==========")
    print(
        "Training normalized duplicate rows:",
        train["normalized"].duplicated().sum()
    )
    print(
        "Holdout normalized duplicate rows:",
        test["normalized"].duplicated().sum()
    )
    print("Train-holdout normalized URL overlap:", len(url_overlap))
    print("Train-holdout registered-domain overlap:", len(domain_overlap))

    print("\n========== LABEL CONFLICT AUDIT ==========")

    conflicts = (
        df.assign(normalized=df["url"].map(normalize_url))
        .groupby("normalized")["label"]
        .nunique()
    )

    conflict_count = int((conflicts > 1).sum())
    print("Normalized URL groups with conflicting labels:", conflict_count)

    if conflict_count:
        conflict_keys = conflicts[conflicts > 1].index
        examples = df[
            df["url"].map(normalize_url).isin(conflict_keys)
        ][["url", "label"]]

        print("\nConflicting examples:")
        print(examples.head(10).to_string(index=False))

    print("\n========== AUDIT SUMMARY ==========")
    print("Normalized URL overlap:", "PASS" if not url_overlap else "CHECK")
    print("Registered-domain separation:", "PASS" if not domain_overlap else "FAIL")
    print("Normalized label consistency:", "PASS" if not conflict_count else "CHECK")

    print("\nAudit completed.")


if __name__ == "__main__":
    main()
