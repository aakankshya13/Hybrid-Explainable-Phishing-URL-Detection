import pandas as pd
import numpy as np

# ---------------- LOAD DATA ----------------
data = pd.read_csv("dataset.csv")

# Convert labels
data['Label'] = data['Label'].map({'good': 0, 'bad': 1})

X = data['URL'].astype(str)
y = data['Label']

print("=== DATASET ===")
print(data.head())

# ---------------- FEATURE EXTRACTION ----------------
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    analyzer='word',
    ngram_range=(1,2),
    max_features=500
)

X_tfidf = vectorizer.fit_transform(X)

# ✅ PRINT TF-IDF INFO
print("\nTF-IDF Shape:", X_tfidf.shape)

def extract_url_features(url):
    url = url.lower()
    return [
        len(url),
        sum(c in ['-', '.', '/', '@'] for c in url),
        sum(c.isdigit() for c in url),
        sum(word in url for word in ['login','verify','secure','update','bank','paypal']) * 3
    ]

custom_features = np.array([extract_url_features(url) for url in X])

from scipy.sparse import hstack
X_final = hstack([X_tfidf, custom_features])

print("Final Feature Shape:", X_final.shape)

# ---------------- MODEL 1 ----------------
from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(n_estimators=200)
rf_model.fit(X_final, y)

print("\nRandom Forest trained!")

# ---------------- MODEL 2 ----------------
def extract_domain_features(url):
    url = url.lower()
    return [
        len(url),
        url.count('.'),
        url.count('-'),
        sum(c.isdigit() for c in url),
        sum(word in url for word in ['login','verify','secure','update','bank','paypal']) * 2,
        1 if 'https' in url else 0
    ]

domain_features = np.array([extract_domain_features(url) for url in X])

from lightgbm import LGBMClassifier

lgbm_model = LGBMClassifier(n_estimators=100, min_data_in_leaf=1)
lgbm_model.fit(domain_features, y)

print("LightGBM trained!")

# ---------------- TEST ----------------
test_url = ["paypal-login-secure-update.com"]

print("\nTEST URL:", test_url[0])

# RF
test_tfidf = vectorizer.transform(test_url)
test_custom = np.array([extract_url_features(test_url[0])])
test_rf = hstack([test_tfidf, test_custom])

rf_pred = rf_model.predict(test_rf)[0]
rf_prob = rf_model.predict_proba(test_rf)[0][1]

print("RF Prediction:", "Phishing" if rf_pred else "Legitimate")

# LGBM
test_domain = np.array([extract_domain_features(test_url[0])])
lgbm_pred = lgbm_model.predict(test_domain)[0]
lgbm_prob = lgbm_model.predict_proba(test_domain)[0][1]

print("LGBM Prediction:", "Phishing" if lgbm_pred else "Legitimate")

# ---------------- HYBRID ----------------
final_score = (0.5 * rf_prob) + (0.5 * lgbm_prob)

print("\nRF Score:", rf_prob)
print("LGBM Score:", lgbm_prob)
print("Final Score:", final_score)

if final_score > 0.4:
    print("\nFINAL RESULT: Phishing")
else:
    print("\nFINAL RESULT: Legitimate")

# ---------------- MANUAL EXPLANATION ----------------
print("\n=== WHY PHISHING (LOGIC) ===")

features = extract_url_features(test_url[0])

print("URL Length:", features[0])
print("Special Characters:", features[1])
print("Digits:", features[2])
print("Suspicious Words Score:", features[3])

# ---------------- SHAP EXPLANATION ----------------
import shap

print("\n=== SHAP EXPLANATION ===")

# Convert sparse → dense
test_dense = test_rf.toarray()

# Create explainer
explainer = shap.TreeExplainer(rf_model)

# FIXED SHAP
shap_values = explainer.shap_values(test_dense, check_additivity=False)

# Feature names
feature_names = list(vectorizer.get_feature_names_out()) + [
    'url_length', 'special_chars', 'digits', 'suspicious_words'
]

# Handle shape
if isinstance(shap_values, list):
    importance = shap_values[1][0]
else:
    importance = shap_values[0]

importance = np.array(importance).flatten()

min_len = min(len(feature_names), len(importance))

# Print important features
for i in range(min_len):
    val = round(float(importance[i]), 3)

    if abs(val) > 0.02:
        if val > 0:
            print(f"{feature_names[i]} → +{val} (Phishing)")
        else:
            print(f"{feature_names[i]} → {val} (Legitimate)")