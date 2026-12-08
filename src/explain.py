"""Explain both branches of the hybrid phishing detector.

The URL-text branch uses exact additive contributions to the SGD decision score.
The structured ExtraTrees branch uses SHAP TreeExplainer. These are different
explanation scales and are deliberately reported separately, not added together.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from src.features import build_features
from src.predict import predict_hybrid_batch

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "hybrid_model.joblib"
REPORTS = ROOT / "reports"


def get_positive_class_shap(explanation):
    """Extract SHAP values for phishing class 1."""
    values = explanation.values
    if isinstance(values, list):
        values = values[1]
    elif values.ndim == 3:
        values = values[:, :, 1]
    return np.asarray(values).reshape(-1)


def explain_url_text_branch(url, pipeline, top_n=10):
    """Explain SGD prediction with additive TF-IDF × coefficient contributions."""
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]

    matrix = vectorizer.transform([url])
    feature_names = vectorizer.get_feature_names_out()
    active_indices = matrix.indices
    active_values = matrix.data

    # Binary SGDClassifier: coef_[0] is the class-1 direction when classes are [0, 1].
    coefficients = classifier.coef_[0]
    contributions = []
    for idx, tfidf_value in zip(active_indices, active_values):
        contribution = float(tfidf_value * coefficients[idx])
        contributions.append({
            "character_ngram": str(feature_names[idx]),
            "tfidf_value": float(tfidf_value),
            "coefficient": float(coefficients[idx]),
            "decision_score_contribution": contribution,
            "direction": (
                "pushes towards phishing"
                if contribution > 0 else
                "pushes towards legitimate"
                if contribution < 0 else "no effect"
            )
        })

    contributions.sort(
        key=lambda item: abs(item["decision_score_contribution"]),
        reverse=True
    )
    decision_score = float(pipeline.decision_function([url])[0])
    return {
        "explained_branch": "Character-level TF-IDF + SGD URL-text branch",
        "branch_phishing_score": round(float(pipeline.predict_proba([url])[0, 1]), 6),
        "decision_score": round(decision_score, 6),
        "intercept": float(classifier.intercept_[0]),
        "top_character_ngram_contributions": contributions[:top_n],
        "interpretation_note": (
            "Each contribution is TF-IDF value multiplied by the learned SGD "
            "coefficient. Positive values push the SGD decision score towards "
            "phishing class 1; negative values push it towards legitimate class 0. "
            "These contributions add to the model decision score (before the "
            "probability transformation); they are not percentage-point changes "
            "in the final hybrid risk."
        )
    }


def explain_structured_branch(url, bundle, top_n=10):
    """Explain ExtraTrees structured-feature prediction with SHAP."""
    lexical, domain = build_features([url], dns=False)
    x = pd.concat(
        [lexical.add_prefix("lex_"), domain.add_prefix("dom_")],
        axis=1
    )
    x = x.reindex(columns=bundle["feature_columns"])

    pipeline = bundle["domain_model"]
    imputer = pipeline.named_steps["imputer"]
    classifier = pipeline.named_steps["classifier"]
    x_imputed = imputer.transform(x)

    explainer = shap.TreeExplainer(classifier)
    explanation = explainer(x_imputed, check_additivity=False)
    shap_values = get_positive_class_shap(explanation)

    score = float(pipeline.predict_proba(x)[0, 1])
    contributions = []
    for name, value, contribution in zip(
        bundle["feature_columns"], x.iloc[0].tolist(), shap_values.tolist()
    ):
        contributions.append({
            "feature": name,
            "feature_value": float(value) if pd.notna(value) else None,
            "shap_value": float(contribution),
            "direction": (
                "increases phishing score" if contribution > 0 else
                "decreases phishing score" if contribution < 0 else
                "no contribution"
            )
        })
    contributions.sort(
        key=lambda item: abs(item["shap_value"]),
        reverse=True
    )
    return {
        "explained_branch": "ExtraTrees structured-feature branch",
        "branch_phishing_score": round(score, 6),
        "top_feature_contributions": contributions[:top_n],
        "interpretation_note": (
            "Positive SHAP values push the structured model towards phishing "
            "class 1; negative values push it towards legitimate class 0. "
            "SHAP explains this branch, not the ground-truth status of the URL."
        )
    }


def explain_complete_hybrid_model(url, bundle, top_n=12):
    """Model-agnostic SHAP explanation of the final hybrid risk score.

    SHAP masks URL text segments and repeatedly calls the complete deployed
    predictor (SGD branch + ExtraTrees branch + confidence-aware fusion).
    The resulting token attributions therefore explain the final fused score,
    rather than either branch in isolation.
    """
    masker = shap.maskers.Text()

    def hybrid_predict(masked_urls):
        # SHAP may pass a NumPy array of strings. Keep a one-dimensional output.
        values = [str(item) for item in masked_urls]
        risks, _, _ = predict_hybrid_batch(values, bundle)
        return np.asarray(risks, dtype=float)

    explainer = shap.Explainer(
        hybrid_predict,
        masker,
        algorithm="permutation"
    )
    token_segments, _ = masker.token_segments(str(url))
    token_count = max(1, len(token_segments))
       # Run multiple permutations to improve explanation stability.
    permutation_runs = 5
    max_evals = (2 * token_count + 1) * permutation_runs
    explanation = explainer([str(url)], max_evals=max_evals)

    values = np.asarray(explanation.values[0], dtype=float).reshape(-1)
    tokens = [str(token) for token in explanation.data[0]]
    base_value = float(np.asarray(explanation.base_values).reshape(-1)[0])
    final_risk, _, _ = predict_hybrid_batch([str(url)], bundle)
    output_value = float(final_risk[0])

    token_contributions = []
    for token, contribution in zip(tokens, values):
        token_contributions.append({
            "url_token": token,
            "shap_value": float(contribution),
            "direction": (
                "increases final hybrid phishing risk" if contribution > 0 else
                "decreases final hybrid phishing risk" if contribution < 0 else
                "no measurable effect"
            )
        })
    token_contributions.sort(
        key=lambda item: abs(item["shap_value"]),
        reverse=True
    )

    return {
        "method": "Model-agnostic SHAP PermutationExplainer with Text masker",
        "explained_output": "Final confidence-aware hybrid phishing risk score",
        "base_value": round(base_value, 8),
        "final_hybrid_risk_score": round(output_value, 8),
        "top_url_token_contributions": token_contributions[:top_n],
        "all_token_contributions": token_contributions,
        "shap_additivity_check": {
            "base_plus_all_token_values": round(base_value + float(values.sum()), 8),
            "model_output": round(output_value, 8),
            "absolute_difference": round(abs(base_value + float(values.sum()) - output_value), 8)
        },
        "evaluation_settings": {
            "token_count": token_count,
            "max_evaluations": max_evals,
            "permutation_runs": permutation_runs,
            "dns_enabled": False
        },
        "interpretation_note": (
            "These SHAP values explain how URL text segments influence the final "
            "hybrid risk score after both ML branches and the confidence-aware "
            "fusion function are executed. Positive values increase the final "
            "phishing risk relative to the masked-text baseline; negative values "
            "decrease it. This is a model-agnostic local explanation, not proof "
            "that a token is malicious. Multiple permutation runs improve "
            "stability, but explanations should still be checked across "
            "repeated executions."
        )
    }


def explain_url(url, top_n=10):
    if not MODEL.exists():
        raise SystemExit("Trained model not found. Run training first.")

    print("Loading trained hybrid model...")
    bundle = joblib.load(MODEL)

    print("Explaining URL-text SGD branch...")
    url_text = explain_url_text_branch(url, bundle["url_model"], top_n)

    print("Explaining structured ExtraTrees branch with SHAP...")
    structured = explain_structured_branch(url, bundle, top_n)

    print("Explaining the complete hybrid prediction with model-agnostic SHAP...")
    hybrid = explain_complete_hybrid_model(url, bundle, top_n)

    result = {
        "url": url,
        "url_text_explanation": url_text,
        "structured_feature_explanation": structured,
        "complete_hybrid_explanation": hybrid,
        "explanation_scope": (
            "The URL-text and structured branches are explained separately, and "
            "a third model-agnostic SHAP explanation masks URL text segments and "
            "re-evaluates the complete two-branch predictor plus confidence-aware "
            "fusion. The complete-hybrid token values explain the final fused risk "
            "score; they are distinct from the branch-specific attribution scales."
        )
    }

    REPORTS.mkdir(exist_ok=True)
    output_file = REPORTS / "hybrid_explanation.json"
    with output_file.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    print("\n========== TWO-BRANCH EXPLANATION ==========")
    print(json.dumps(result, indent=2))
    print("\nSaved explanation to:", output_file)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Explain both branches of the hybrid phishing detector."
    )
    parser.add_argument("url", help="URL to explain")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()
    explain_url(args.url, top_n=args.top)
