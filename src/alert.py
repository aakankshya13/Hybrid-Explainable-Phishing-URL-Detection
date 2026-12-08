"""Generate a hybrid phishing alert with explanations for both branches."""
import argparse
import hashlib
import json
from pathlib import Path

from src.predict import predict
from src.explain import explain_url

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

FEATURE_DESCRIPTIONS = {
    "lex_https": "Whether HTTPS is used in the URL",
    "dom_https": "Whether HTTPS is used in the parsed domain URL",
    "lex_suspicious_token_count": "Number of suspicious words in the URL",
    "lex_host_length": "Length of the hostname",
    "lex_url_length": "Total length of the URL",
    "lex_path_length": "Length of the URL path",
    "lex_query_length": "Length of the URL query",
    "lex_special_char_count": "Number of special characters",
    "lex_hyphen_count": "Number of hyphens",
    "lex_dot_count": "Number of dots",
    "lex_digit_count": "Number of digits",
    "lex_subdomain_count": "Number of subdomains",
    "lex_ip_in_host": "Whether the hostname is an IP address",
    "lex_has_punycode": "Whether the hostname contains punycode",
    "lex_at_count": "Number of @ symbols",
    "lex_question_count": "Number of question marks",
    "lex_equals_count": "Number of equals signs",
    "lex_ampersand_count": "Number of ampersands",
    "dom_domain_length": "Length of the registered domain name",
    "dom_suffix_length": "Length of the domain suffix",
    "dom_subdomain_count": "Number of domain subdomains",
    "dom_host_is_ip": "Whether the domain hostname is an IP address",
}


def describe_structured_feature(item):
    name = item["feature"]
    return {
        "feature": name,
        "description": FEATURE_DESCRIPTIONS.get(name, name.replace("_", " ")),
        "observed_value": item["feature_value"],
        "shap_contribution": round(item["shap_value"], 6),
        "effect": item["direction"]
    }


def generate_alert(url):
    print("\nGenerating hybrid phishing alert...")
    prediction_result = predict(url)
    explanation_result = explain_url(url)

    url_text_items = explanation_result["url_text_explanation"]["top_character_ngram_contributions"]
    structured_items = explanation_result["structured_feature_explanation"]["top_feature_contributions"]

    structured_positive = [
        describe_structured_feature(item)
        for item in structured_items if item["shap_value"] > 0
    ]
    structured_negative = [
        describe_structured_feature(item)
        for item in structured_items if item["shap_value"] < 0
    ]

    url_text_positive = [
        item for item in url_text_items
        if item["decision_score_contribution"] > 0
    ]
    url_text_negative = [
        item for item in url_text_items
        if item["decision_score_contribution"] < 0
    ]

    risk = prediction_result["risk_score"]
    if risk >= 0.5:
        alert_message = (
            "Warning: The hybrid model identifies this URL as potentially "
            "phishing. Review it carefully before interacting with it."
        )
        alert_status = "POTENTIALLY PHISHING"
    else:
        alert_message = (
            "The hybrid model classifies this URL as likely legitimate. "
            "This does not guarantee that the website is safe."
        )
        alert_status = "LIKELY LEGITIMATE"

    alert = {
        "url": url,
        "alert_status": alert_status,
        "risk_score": prediction_result["risk_score"],
        "risk_percentage": prediction_result["risk_percentage"],
        "branch_scores": {
            "url_text": prediction_result["url_text_branch_score"],
            "structured_domain": prediction_result["domain_branch_score"]
        },
        "fusion_method": prediction_result["fusion_method"],
        "fusion_breakdown": prediction_result["fusion_breakdown"],
        "alert_message": alert_message,
        "explanations": {
            "url_text_branch": {
                "method": "TF-IDF × SGD coefficient additive decision-score attribution",
                "decision_score": explanation_result["url_text_explanation"]["decision_score"],
                "top_character_ngram_contributions": url_text_items,
                "patterns_pushing_towards_phishing": url_text_positive,
                "patterns_pushing_towards_legitimate": url_text_negative,
                "interpretation_note": explanation_result["url_text_explanation"]["interpretation_note"]
            },
            "structured_domain_branch": {
                "method": "SHAP TreeExplainer",
                "top_feature_contributions": structured_items,
                "features_increasing_phishing_score": structured_positive,
                "features_decreasing_phishing_score": structured_negative,
                "interpretation_note": explanation_result["structured_feature_explanation"]["interpretation_note"]
            }
        },
        "complete_hybrid_explanation": explanation_result["complete_hybrid_explanation"],
        "explanation_scope": explanation_result["explanation_scope"],
        "limitations": [
            "Branch-specific attributions use different scales and must not be directly added.",
            "The model-agnostic hybrid SHAP explanation is a local approximation based on masked URL text segments and the complete deployed prediction pipeline.",
            "The hybrid SHAP explanation uses one permutation run for speed; increase permutation runs for more stable research estimates.",
            "Model scores are not necessarily calibrated real-world probabilities.",
            "A model prediction is not proof that a URL is malicious or safe.",
            "The URL was not opened or fetched; DNS lookup was disabled."
        ]
    }

    url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    REPORTS.mkdir(exist_ok=True)
    output_file = REPORTS / f"alert_{url_hash}.json"
    with output_file.open("w", encoding="utf-8") as file:
        json.dump(alert, file, indent=2)

    print("\n========== EXPLAINABLE HYBRID PHISHING ALERT ==========")
    print("URL:", alert["url"])
    print("STATUS:", alert["alert_status"])
    print("HYBRID RISK:", str(alert["risk_percentage"]) + "%")
    print("\nBranch scores:")
    print("URL-text:", alert["branch_scores"]["url_text"])
    print("Structured:", alert["branch_scores"]["structured_domain"])
    print("\nFusion weighted components:")
    print(json.dumps(alert["fusion_breakdown"], indent=2))

    print("\nURL-text branch: strongest character patterns")
    for item in url_text_items[:5]:
        print(
            f"- {item['character_ngram']!r}: "
            f"{item['direction']} "
            f"(decision contribution: {item['decision_score_contribution']:+.5f})"
        )

    print("\nStructured branch: strongest SHAP features")
    for item in structured_items[:5]:
        print(
            f"- {FEATURE_DESCRIPTIONS.get(item['feature'], item['feature'])}: "
            f"{item['direction']} (SHAP: {item['shap_value']:+.5f})"
        )

    print("\nComplete hybrid SHAP: strongest URL-token contributions")
    for item in alert["complete_hybrid_explanation"]["top_url_token_contributions"][:5]:
        print(
            f"- {item['url_token']!r}: {item['direction']} "
            f"(SHAP: {item['shap_value']:+.6f})"
        )
    print("Hybrid SHAP additivity check:", alert["complete_hybrid_explanation"]["shap_additivity_check"])

    print("\nAlert:", alert["alert_message"])
    print("\nSaved alert report:", output_file)
    return alert


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate a two-branch explainable hybrid phishing alert."
    )
    parser.add_argument("url", help="URL to analyse without opening it")
    args = parser.parse_args()
    generate_alert(args.url)
