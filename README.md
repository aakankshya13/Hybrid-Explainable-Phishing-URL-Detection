# Hybrid Explainable Phishing URL Detection

A defensive research project that combines URL-text features and domain-intelligence features, compares standalone models with a confidence-aware hybrid decision, and provides feature-level explanations.

## Important data policy

- The repository **does not contain fabricated URLs or pretend to contain downloaded real-world data**.
- Run the collection scripts to retrieve permitted public feeds at your end.
- Feed availability, terms, API keys, and rate limits can change. Check each source's terms before use.
- PhishTank may require an application key. OpenPhish community feed and URLhaus provide public threat-intelligence feeds subject to their terms.
- Tranco provides ranked domains, not verified safe URLs. Those records are marked `weak_benign_proxy`; do not treat them as ground-truth benign labels in a high-stakes evaluation.
- PhiUSIIL can be imported from a copy you obtain under its applicable terms. The project does not redistribute it.
- URLhaus includes malware-related URLs and is **not synonymous with phishing**. Its rows are tagged separately; exclude them from phishing-only experiments unless your research question explicitly includes broader malicious URLs.

## Project layout

```text
Hybrid_Explainable_Phishing_Detection/
├── config/
│   └── sources.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
├── models/
├── reports/
├── src/
│   ├── collect.py
│   ├── dataset.py
│   ├── features.py
│   ├── train.py
│   ├── explain.py
│   └── predict.py
├── tests/
├── .env.example
├── requirements.txt
└── README.md
```

## Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

If PowerShell blocks activation, use Command Prompt:
```bat
.venv\Scripts\activate.bat
```

## 1. Collect real-world data

```powershell
python -m src.collect --sources openphish,urlhaus,tranco
```

Optional PhishTank (if you have a permitted download URL or API key):
```powershell
# Put your key in .env; see .env.example
python -m src.collect --sources phishtank
```

Collector outputs go to `data/raw/`. It records source and collection timestamp. It does not visit collected URLs.

To import a separately downloaded PhiUSIIL CSV:
```powershell
python -m src.dataset --import-csv "C:\path\to\PhiUSIIL.csv" --source phiusiil
```
See `src/dataset.py` for accepted column aliases and label mapping. Inspect the imported schema before training.

## 2. Build a clean dataset

```powershell
python -m src.dataset --build
```

Output: `data/processed/urls.csv`

Default training excludes `weak_benign_proxy` records and excludes URLhaus rows from phishing-only classification. You can explicitly opt into broader experiments only after reviewing the labels.

## 3. Train and evaluate

```powershell
python -m src.train
```

The training script:
- extracts URL lexical and domain/DNS features;
- uses a domain-grouped holdout to reduce same-domain leakage;
- compares URL-only, domain-only, simple-average and adaptive hybrid predictions;
- saves metrics and a fitted model bundle under `models/` and `reports/`.

A random/grouped split is not a substitute for a proper temporal evaluation. For a research submission, collect multiple dated snapshots and run a separate time-based test set.

## 4. Predict a URL

```powershell
python -m src.predict "https://example.com/login"
```

The prediction script analyses the URL string and attempts DNS resolution. It does **not** open the URL in a browser or submit credentials.

## 5. Explanations

```powershell
python -m src.explain
```

This prints permutation-based feature importance from the trained models. Optional SHAP support can be installed with:
```powershell
pip install shap
```
Then the script attempts SHAP explanations where supported. SHAP explanations are model-feature contributions, not proof that a site is malicious.

## Research design and limitations

### Proposed contribution to test (not a guaranteed novelty claim)
1. Two complementary feature branches: character/lexical URL signals and domain/DNS signals.
2. Reliability-aware fusion that reduces the influence of a branch when its evidence is missing or unreliable.
3. Branch-specific explanations and comparative evaluation.
4. Source-aware, domain-grouped evaluation and, where snapshots permit, temporal evaluation.

The project must demonstrate experimentally that the fusion improves relevant metrics over its baselines. Do not claim novelty or superiority solely because the system uses Random Forest, LightGBM, TF-IDF, or SHAP.

### Metrics
The evaluation reports precision, recall, F1, ROC-AUC (when defined), false-positive rate, and confusion matrix. Accuracy alone is insufficient, especially with class imbalance.

### Safe handling
- Do not open suspicious URLs on your normal machine.
- Use isolated infrastructure for any future live analysis.
- DNS/WHOIS signals can be missing, stale, privacy-protected, or unavailable.
- A newly registered domain is not automatically phishing.
- A high score is a risk estimate, not a definitive verdict.


## Updated: two-branch explainability (December 2026)

The current implementation now explains **both prediction branches**:

- **URL-text branch:** character-level TF-IDF + SGD. The explanation reports active character n-grams and their additive contributions to the SGD decision score (`TF-IDF value × learned coefficient`). Positive values push towards phishing; negative values push towards legitimate.
- **Structured-feature branch:** ExtraTrees with SHAP TreeExplainer. The explanation reports the strongest feature contributions for the structured branch.
- **Fusion explanation:** the prediction and alert JSON report each branch probability, confidence-derived weight, and its weighted component in the final confidence-aware risk score.

### Complete hybrid-model explanation (model-agnostic SHAP)

The explanation pipeline additionally runs a model-agnostic SHAP `PermutationExplainer` with a text masker over the original URL string. For each masked URL variant, it calls the **complete deployed predictor**: character-level SGD, structured ExtraTrees, and the confidence-aware fusion formula. The resulting token-level SHAP values therefore explain the final fused hybrid risk score, rather than just one branch.

The report includes the masked-text baseline, final hybrid risk, top URL-token contributions, and an additivity check (`base value + all token SHAP values` versus the model output). Positive contributions increase the final hybrid risk relative to the baseline; negative contributions decrease it. The existing branch-specific explanations remain available for more detailed branch diagnostics.

For speed, the default implementation uses one forward/reverse permutation run. This is an approximate local explanation; for research-grade stability, increase the permutation budget/runs and report the setting. SHAP text masking can also produce perturbed URL strings that are not real URLs, so interpret these as model-attribution experiments, not as evidence about actual domain ownership or live network behaviour.

The branch-specific attribution scales must still not be added together. The complete-hybrid SHAP values are a separate explanation computed directly against the final fused prediction function.

### Run on Windows Command Prompt

Activate the project's existing virtual environment, then run these commands from the project root:

```bat
python -m src.predict "http://secure-login-account-verify.example.com/login"
python -m src.explain "http://secure-login-account-verify.example.com/login"
python -m src.alert "http://secure-login-account-verify.example.com/login"
```

For a legitimate comparison:

```bat
python -m src.alert "https://www.google.com"
```

Outputs:
- `reports/hybrid_explanation.json` — separate branch explanations plus model-agnostic SHAP for the final fused hybrid score.
- `reports/alert_<URL-hash>.json` — final alert, both branch explanations, complete-hybrid SHAP, and fusion breakdown.

`src.alert` runs prediction and both explanations together. It does not open or fetch the URL. DNS is disabled to match the feature set used during training.

### Dependency/model compatibility

The supplied trained model bundle was created with scikit-learn **1.9.1**. Use the project's existing virtual environment that contains the matching scikit-learn version. Loading a model saved by a different scikit-learn version can produce compatibility warnings or unpredictable behaviour. SHAP is now listed as a required dependency because the explanation and alert commands use it.
