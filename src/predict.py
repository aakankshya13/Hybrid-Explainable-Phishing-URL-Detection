"""Predict phishing risk using the trained hybrid model. The URL is not opened or fetched."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.features import build_features

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "hybrid_model.joblib"


def predict_hybrid_batch(urls, bundle):
    """Return hybrid risk and branch probabilities for a batch of URL strings.

    This is the exact deployed confidence-aware fusion function and is also
    used by the model-agnostic SHAP explainer. URLs are parsed locally only;
    websites are not opened and DNS is disabled.
    """
    urls = [str(url) for url in urls]
    p_url = bundle["url_model"].predict_proba(urls)[:, 1].astype(float)

    lexical, domain = build_features(urls, dns=False)
    x = pd.concat(
        [lexical.add_prefix("lex_"), domain.add_prefix("dom_")],
        axis=1
    ).reindex(columns=bundle["feature_columns"])
    p_domain = bundle["domain_model"].predict_proba(x)[:, 1].astype(float)

    confidence_url = abs(p_url - 0.5) * 2
    confidence_domain = abs(p_domain - 0.5) * 2
    weight_url = 0.5 + 0.5 * confidence_url
    weight_domain = 0.5 + 0.5 * confidence_domain
    risk = (weight_url * p_url + weight_domain * p_domain) / (weight_url + weight_domain)
    return risk.astype(float), p_url, p_domain


def predict(url):
    if not MODEL.exists():
        raise SystemExit("Model not found. Run python -m src.train first.")

    bundle = joblib.load(MODEL)

    # Run both branches and the exact deployed fusion formula.
    risk_values, p_url_values, p_domain_values = predict_hybrid_batch([url], bundle)
    risk = float(risk_values[0])
    p_url = float(p_url_values[0])
    p_domain = float(p_domain_values[0])

    confidence_url = abs(p_url - 0.5) * 2
    confidence_domain = abs(p_domain - 0.5) * 2
    weight_url = 0.5 + 0.5 * confidence_url
    weight_domain = 0.5 + 0.5 * confidence_domain
    total_weight = weight_url + weight_domain
    url_weighted_component = (weight_url * p_url) / total_weight
    domain_weighted_component = (weight_domain * p_domain) / total_weight

    result = {
        "url": url,
        "risk_score": round(float(risk), 4),
        "risk_percentage": round(float(risk) * 100, 2),
        "prediction": "POTENTIALLY PHISHING" if risk >= 0.5 else "LIKELY LEGITIMATE",
        "url_text_branch_score": round(p_url, 4),
        "domain_branch_score": round(p_domain, 4),
        "fusion_method": "confidence_aware_fusion",
        "fusion_breakdown": {
            "url_text_weight": round(float(weight_url), 6),
            "structured_domain_weight": round(float(weight_domain), 6),
            "total_weight": round(float(total_weight), 6),
            "url_text_weighted_risk_component": round(float(url_weighted_component), 6),
            "structured_domain_weighted_risk_component": round(float(domain_weighted_component), 6),
            "explanation": (
                "Each branch probability is multiplied by its confidence-derived "
                "weight and divided by the sum of both weights. The two weighted "
                "components sum to the final hybrid risk score."
            )
        },
        "dns_used": False,
        "caution": (
            "Model estimate only, not a definitive verdict. "
            "The URL was not opened or fetched."
        )
    }

    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    args = parser.parse_args()
    predict(args.url)
