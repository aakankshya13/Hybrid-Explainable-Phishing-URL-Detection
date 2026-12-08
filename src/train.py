
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from src.features import build_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "urls_clean.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"


def get_domain(url):
    from src.features import parsed
    p, host, ext = parsed(url)
    return ext.registered_domain or host


def metrics(y, pred, prob):
    result = {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "false_positive_rate": float(
            (((np.asarray(y) == 0) & (np.asarray(pred) == 1)).sum())
            / max(1, (np.asarray(y) == 0).sum())
        ),
        "confusion_matrix": confusion_matrix(
            y, pred, labels=[0, 1]
        ).tolist()
    }

    try:
        result["roc_auc"] = float(roc_auc_score(y, prob))
    except ValueError:
        result["roc_auc"] = None

    return result


def main():
    if not DATA.exists():
        raise SystemExit("Run python -m src.dataset --build first.")

    print("Loading labelled PhiUSIIL data...")

    df = pd.read_csv(
        DATA,
        usecols=["url", "label", "source", "label_quality"]
    )

    # Main benchmark uses PhiUSIIL only.
    df = df[df["source"] == "phiusiil"].copy()
    df = df.dropna(subset=["url", "label"])
    df["label"] = df["label"].astype(int)
    df = df.drop_duplicates(subset=["url"])

    if df["label"].nunique() != 2:
        raise SystemExit("Both classes are required.")

    print("PhiUSIIL records:", len(df))
    print("Class distribution:")
    print(df["label"].value_counts().sort_index())

    print("\nPreparing domain groups...")
    groups = df["url"].map(get_domain)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(df, df["label"], groups)
    )

    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    y_train = train_df["label"].values
    y_test = test_df["label"].values

    print("Training records:", len(train_df))
    print("Holdout records:", len(test_df))

    # URL-text branch:
    # Character-level TF-IDF + memory-efficient SGD classifier.
    print("\nTraining URL-text branch...")

    url_model = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            max_features=8000,
            min_df=2,
            sublinear_tf=True,
            dtype=np.float32
        )),
        ("classifier", SGDClassifier(
            loss="log_loss",
            alpha=0.0001,
            max_iter=25,
            tol=0.001,
            class_weight="balanced",
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=3
        ))
    ])

    url_model.fit(train_df["url"].tolist(), y_train)

    print("URL-text branch trained.")

    # Structured branch:
    # URL lexical and domain-derived features.
    # DNS is deliberately disabled for bulk training.
    print("\nExtracting structured features...")

    lex_train, dom_train = build_features(
        train_df["url"].tolist(), dns=False
    )

    lex_test, dom_test = build_features(
        test_df["url"].tolist(), dns=False
    )

    # DNS is not part of this training version.
    dom_train = dom_train.drop(
        columns=["dns_resolves"], errors="ignore"
    )
    dom_test = dom_test.drop(
        columns=["dns_resolves"], errors="ignore"
    )

    x_train = pd.concat([
        lex_train.add_prefix("lex_"),
        dom_train.add_prefix("dom_")
    ], axis=1)

    x_test = pd.concat([
        lex_test.add_prefix("lex_"),
        dom_test.add_prefix("dom_")
    ], axis=1)

    domain_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", ExtraTreesClassifier(
            n_estimators=120,
            max_depth=20,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            n_jobs=2,
            random_state=42
        ))
    ])

    print("Training domain-feature branch...")
    domain_model.fit(x_train, y_train)

    print("Domain-feature branch trained.")

    # Predictions
    print("\nEvaluating both branches...")

    p_url = url_model.predict_proba(
        test_df["url"].tolist()
    )[:, 1]

    p_domain = domain_model.predict_proba(
        x_test
    )[:, 1]

    # Baseline fusion
    p_average = (p_url + p_domain) / 2

    # Experimental confidence-aware fusion.
    confidence_url = np.abs(p_url - 0.5) * 2
    confidence_domain = np.abs(p_domain - 0.5) * 2

    weight_url = 0.5 + 0.5 * confidence_url
    weight_domain = 0.5 + 0.5 * confidence_domain

    p_hybrid = (
        weight_url * p_url +
        weight_domain * p_domain
    ) / (weight_url + weight_domain)

    predictions = {
        "url_text_sgd": (p_url >= 0.5, p_url),
        "domain_extra_trees": (p_domain >= 0.5, p_domain),
        "simple_average": (p_average >= 0.5, p_average),
        "confidence_aware_fusion": (
            p_hybrid >= 0.5, p_hybrid
        )
    }

    results = {}

    for name, (pred, prob) in predictions.items():
        results[name] = metrics(
            y_test, pred.astype(int), prob
        )

    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)

    # Save trained models.
    joblib.dump({
        "url_model": url_model,
        "domain_model": domain_model,
        "feature_columns": list(x_train.columns),
        "fusion": "confidence_aware_experimental",
        "training_source": "phiusiil",
        "dns_enabled_during_training": False
    }, MODELS / "hybrid_model.joblib")

    with (REPORTS / "evaluation_metrics.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(results, f, indent=2)

    with (REPORTS / "classification_report.txt").open(
        "w", encoding="utf-8"
    ) as f:
        f.write("Domain-grouped PhiUSIIL holdout\n\n")
        f.write(classification_report(
            y_test,
            (p_hybrid >= 0.5).astype(int),
            zero_division=0
        ))
        f.write("\n\nMetrics:\n")
        f.write(json.dumps(results, indent=2))

    print("\n========== EVALUATION RESULTS ==========")
    print(json.dumps(results, indent=2))

    # Separate OpenPhish challenge-set evaluation.
    print("\nChecking independent OpenPhish data...")

    external = pd.read_csv(
        DATA,
        usecols=["url", "label", "source"]
    )
    external = external[external["source"] == "openphish"]
    external = external.dropna(subset=["url"])

    training_domains = set(groups)
    external["domain"] = external["url"].map(get_domain)

    # Remove domains already seen in the training benchmark.
    external = external[
        ~external["domain"].isin(training_domains)
    ]

    if len(external):
        external_scores = url_model.predict_proba(
            external["url"].tolist()
        )[:, 1]

        print("Independent OpenPhish URLs:", len(external))
        print(
            "Detected as phishing:",
            int((external_scores >= 0.5).sum())
        )
        print(
            "Detection rate:",
            round(float((external_scores >= 0.5).mean()), 4)
        )
        print(
            "Note: this is a phishing-only challenge set, "
            "not a complete external classification benchmark."
        )
    else:
        print("No unseen OpenPhish domains available.")

    print("\nModels saved in models/")
    print("Metrics saved in reports/")
    print("Training completed.")


if __name__ == "__main__":
    main()
