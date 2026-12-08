"""Train branch models and evaluate grouped holdout with confidence-aware fusion."""
import json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import clone
import joblib
from src.features import build_features, make_vectorizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "urls_clean.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

def get_domain(url):
    from src.features import parsed
    return parsed(url)[2].registered_domain or parsed(url)[1]

def metrics(y, pred, prob):
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "false_positive_rate": float(((np.asarray(y)==0) & (np.asarray(pred)==1)).sum() / max(1, (np.asarray(y)==0).sum())),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0,1]).tolist()
    }
    try: out["roc_auc"] = float(roc_auc_score(y, prob))
    except Exception: out["roc_auc"] = None
    return out

def main():
    if not DATA.exists():
        raise SystemExit("Dataset missing. Run: python -m src.collect, then python -m src.dataset --build")
    df = pd.read_csv(DATA)
    # Exclude weak benign proxies and non-phishing URLhaus feed rows from the phishing-only task.
    df = df[~df["label_quality"].eq("weak_benign_proxy")]
    df = df[~df["label_quality"].eq("feed_reported_malicious_not_phishing_specific")]
    df = df.drop_duplicates("url").dropna(subset=["url", "label"])
    df["label"] = df["label"].astype(int)
    if df["label"].nunique() < 2 or df["label"].value_counts().min() < 5:
        raise SystemExit("Need at least 5 examples from each class. Collect/import more labelled data.")
    groups = df["url"].map(get_domain)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(df, df["label"], groups))
    tr, te = df.iloc[train_idx], df.iloc[test_idx]
    ytr, yte = tr["label"].values, te["label"].values
    # URL-text branch: character n-gram TF-IDF + Random Forest.
    url_model = Pipeline([
        ("tfidf", make_vectorizer()),
        ("clf", RandomForestClassifier(n_estimators=350, class_weight="balanced",
                                       min_samples_leaf=1, n_jobs=-1, random_state=42))
    ])
    # Domain/lexical branch: structured URL and DNS signals.
    lx_tr, dm_tr = build_features(tr["url"].tolist(), dns=True)
    lx_te, dm_te = build_features(te["url"].tolist(), dns=True)
    xtr = pd.concat([lx_tr.add_prefix("lex_"), dm_tr.add_prefix("dom_")], axis=1)
    xte = pd.concat([lx_te.add_prefix("lex_"), dm_te.add_prefix("dom_")], axis=1)
    domain_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
        ("clf", ExtraTreesClassifier(n_estimators=350, class_weight="balanced",
                                     n_jobs=-1, random_state=42))
    ])
    print(f"Training rows: {len(tr)} | Holdout rows: {len(te)}")
    url_model.fit(tr["url"].tolist(), ytr)
    domain_model.fit(xtr, ytr)
    p_url = url_model.predict_proba(te["url"].tolist())[:,1]
    p_dom = domain_model.predict_proba(xte)[:,1]
    # Branch confidence is distance from uncertainty (0.5); evidence reliability
    # also accounts for DNS availability. This is a testable heuristic, not a proven gain.
    dns_known = dm_te["dns_resolves"].notna().astype(float).values
    c_url = np.abs(p_url - 0.5) * 2
    c_dom = np.abs(p_dom - 0.5) * 2
    w_url = 0.5 * (0.5 + 0.5*c_url)
    w_dom = 0.5 * (0.5 + 0.5*c_dom) * (0.7 + 0.3*dns_known)
    p_hybrid = (w_url*p_url + w_dom*p_dom) / np.maximum(w_url+w_dom, 1e-9)
    preds = {
        "url_text_random_forest": (p_url >= .5, p_url),
        "domain_features_extra_trees": (p_dom >= .5, p_dom),
        "simple_average_fusion": (((p_url+p_dom)/2) >= .5, (p_url+p_dom)/2),
        "adaptive_confidence_fusion": ((p_hybrid >= .5), p_hybrid)
    }
    results = {name: metrics(yte, pred.astype(int), prob) for name,(pred,prob) in preds.items()}
    MODELS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
    joblib.dump({"url_model":url_model, "domain_model":domain_model,
                 "feature_columns":list(xtr.columns), "fusion":"confidence_reliability_heuristic"},
                MODELS/"hybrid_model.joblib")
    with (REPORTS/"evaluation_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with (REPORTS/"classification_report.txt").open("w", encoding="utf-8") as f:
        f.write("Holdout classification report (adaptive fusion)\n")
        f.write(classification_report(yte, (p_hybrid>=.5).astype(int), zero_division=0))
        f.write("\n\nMetrics:\n"+json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print("\nSaved models/hybrid_model.joblib and reports/evaluation_metrics.json")
    print("Research note: report these measured results honestly; do not treat this one split as temporal validation.")

if __name__ == "__main__":
    main()
