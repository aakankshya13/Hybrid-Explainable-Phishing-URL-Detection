
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

metrics_path = REPORTS / "evaluation_metrics.json"

with metrics_path.open("r", encoding="utf-8") as f:
    results = json.load(f)

models = [
    "url_text_sgd",
    "domain_extra_trees",
    "simple_average",
    "confidence_aware_fusion"
]

summary = []

for name in models:
    if name not in results:
        raise SystemExit(f"Missing evaluation result: {name}")

    m = results[name]

    summary.append({
        "model": name,
        "accuracy": m["accuracy"],
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1"],
        "false_positive_rate": m["false_positive_rate"],
        "roc_auc": m["roc_auc"]
    })

baseline = results["url_text_sgd"]

for item in summary:
    item["f1_improvement_vs_url_text"] = (
        item["f1"] - baseline["f1"]
    )

output = {
    "experiment": "Hybrid phishing detection ablation study",
    "evaluation_dataset": "Cleaned PhiUSIIL",
    "split_method": "GroupShuffleSplit by registered domain",
    "threshold": 0.5,
    "results": summary,
    "interpretation": [
        "Individual branches are compared with two fusion methods.",
        "Fusion performance is evaluated on the same holdout set.",
        "Confidence-aware fusion is experimental and is not shown "
        "to outperform simple averaging in these results."
    ]
}

with (REPORTS / "ablation_study.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(output, f, indent=2)

with (REPORTS / "ablation_study.txt").open(
    "w", encoding="utf-8"
) as f:
    f.write("HYBRID PHISHING DETECTION - ABLATION STUDY\n")
    f.write("=" * 55 + "\n\n")
    f.write("Dataset: Cleaned PhiUSIIL\n")
    f.write("Split: Domain-grouped holdout\n")
    f.write("Classification threshold: 0.5\n\n")

    for item in summary:
        f.write(f"Model: {item['model']}\n")
        f.write(f"Accuracy: {item['accuracy']:.6f}\n")
        f.write(f"Precision: {item['precision']:.6f}\n")
        f.write(f"Recall: {item['recall']:.6f}\n")
        f.write(f"F1-score: {item['f1']:.6f}\n")
        f.write(f"ROC-AUC: {item['roc_auc']:.6f}\n")
        f.write(
            "F1 improvement vs URL-text: "
            f"{item['f1_improvement_vs_url_text']:.6f}\n\n"
        )

print("Ablation report generated successfully.")
print("Saved: reports/ablation_study.json")
print("Saved: reports/ablation_study.txt")
