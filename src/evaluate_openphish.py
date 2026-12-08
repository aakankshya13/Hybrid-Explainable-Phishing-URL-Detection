
import json
from pathlib import Path

import joblib
import pandas as pd
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from src.train import DATA, get_domain
from src.features import build_features


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "hybrid_model.joblib"
REPORTS = ROOT / "reports"


def main():
    print("Loading saved hybrid model...")

    model = joblib.load(MODEL_PATH)

    url_model = model["url_model"]
    domain_model = model["domain_model"]
    feature_columns = model["feature_columns"]

    print("Loading OpenPhish challenge dataset...")

    df = pd.read_csv(
        DATA,
        usecols=["url", "label", "source"]
    )

    df = df[df["source"] == "openphish"].copy()
    df = df.dropna(subset=["url"])
    df = df.drop_duplicates(subset=["url"])

    print("Original OpenPhish URLs:", len(df))

    print("Removing previously seen training domains...")

    training = pd.read_csv(
        DATA,
        usecols=["url", "source"]
    )

    training = training[training["source"] == "phiusiil"]
    training_domains = set(training["url"].map(get_domain))

    df["domain"] = df["url"].map(get_domain)

    df = df[
        ~df["domain"].isin(training_domains)
    ].copy()

    if df.empty:
        raise SystemExit("No unseen OpenPhish domains available.")

    urls = df["url"].tolist()

    print("Independent unseen-domain URLs:", len(urls))

    print("\nExtracting structured features...")

    lex, dom = build_features(urls, dns=False)

    dom = dom.drop(
        columns=["dns_resolves"],
        errors="ignore"
    )

    x = pd.concat([
        lex.add_prefix("lex_"),
        dom.add_prefix("dom_")
    ], axis=1)

    x = x.reindex(columns=feature_columns)

    print("Generating predictions...")

    p_url = url_model.predict_proba(urls)[:, 1]
    p_domain = domain_model.predict_proba(x)[:, 1]

    p_average = (p_url + p_domain) / 2

    confidence_url = np.abs(p_url - 0.5) * 2
    confidence_domain = np.abs(p_domain - 0.5) * 2

    weight_url = 0.5 + 0.5 * confidence_url
    weight_domain = 0.5 + 0.5 * confidence_domain

    p_confidence = (
        weight_url * p_url +
        weight_domain * p_domain
    ) / (weight_url + weight_domain)

    predictions = {
        "url_text_sgd": p_url,
        "domain_extra_trees": p_domain,
        "simple_average": p_average,
        "confidence_aware_fusion": p_confidence
    }

    results = {}

    for name, scores in predictions.items():
        predicted = (scores >= 0.5).astype(int)

        results[name] = {
            "detected_phishing": int(predicted.sum()),
            "missed_phishing": int(len(predicted) - predicted.sum()),
            "detection_rate": float(predicted.mean()),
            "mean_phishing_score": float(scores.mean()),
            "minimum_phishing_score": float(scores.min()),
            "maximum_phishing_score": float(scores.max())
        }

    output = {
        "experiment": "Independent OpenPhish hybrid challenge evaluation",
        "dataset": "OpenPhish",
        "evaluated_urls": len(urls),
        "previously_seen_domains_removed": True,
        "dns_enabled": False,
        "threshold": 0.5,
        "evaluation_type": "Phishing-only detection test",
        "limitations": [
            "OpenPhish contains phishing-only examples.",
            "False-positive rate and specificity cannot be calculated.",
            "This is not a complete binary classification benchmark."
        ],
        "results": results
    }

    REPORTS.mkdir(exist_ok=True)

    report_path = REPORTS / "openphish_hybrid_evaluation.json"

    with report_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("\n========== OPENPHISH HYBRID EVALUATION ==========")
    print(json.dumps(output, indent=2))

    print("\nReport saved:", report_path)


if __name__ == "__main__":
    main()
