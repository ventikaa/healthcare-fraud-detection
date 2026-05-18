# Healthcare Claims Fraud Detection

End-to-end ML pipeline for detecting fraudulent Medicare Part D prescribers. Uses CMS public data cross-referenced against the OIG exclusions list to flag providers for investigation.

**Live API:** `https://0ertnm6wy2.execute-api.us-east-1.amazonaws.com`

---

## What it does

Takes a Medicare prescriber's NPI and their billing patterns, returns a fraud probability score and an explanation of which features drove the flag. Built to be auditable — every prediction comes with SHAP values showing exactly why the model made its decision.

---

## Architecture

```
CMS Medicare Data (26M rows)
        +
OIG LEIE Exclusions List
        |
        v
   Pandas EDA
   (sampled, local)
        |
        v
Feature Engineering
(37 features — ratios, specialty
deviation, opioid flags, target encoding)
        |
        v
XGBoost Classifier
+ MLflow experiment tracking
+ SHAP explainability
        |
        v
FastAPI  →  AWS Lambda  →  API Gateway
                               |
                               v
                        POST /predict
                    fraud_score + SHAP
```

---

## Model Performance

| Metric | Score |
|---|---|
| AUC-ROC | see MLflow |
| Precision | see MLflow |
| Recall | see MLflow |
| F1 | see MLflow |

Class imbalance: ~0.5% fraud rate — handled with `scale_pos_weight` in XGBoost.

---

## API Usage

**Health check:**
```bash
curl https://0ertnm6wy2.execute-api.us-east-1.amazonaws.com/health
```

**Predict:**
```bash
curl -X POST https://0ertnm6wy2.execute-api.us-east-1.amazonaws.com/predict \
  -H "Content-Type: application/json" \
  -d '{
    "npi": "1234567890",
    "features": {
      "total_claims_sum": 1500,
      "total_drug_cost_sum": 45000,
      "avg_cost_per_claim": 30,
      "opioid_claim_rate": 0.45,
      "dev_cost_per_claim": 2.3
    }
  }'
```

**Response:**
```json
{
  "npi": "1234567890",
  "fraud_score": 0.34,
  "risk_level": "LOW",
  "top_shap_features": [
    {
      "feature": "avg_days_per_claim",
      "shap_value": 0.2575,
      "direction": "fraud",
      "raw_value": 27.33
    }
  ]
}
```

Risk levels: `LOW` (< 0.40) · `MEDIUM` (0.40–0.75) · `HIGH` (> 0.75)

---

## Latency

| | Time |
|---|---|
| Cold start | ~330ms |
| Warm inference | ~1.3s |

---

## Project Structure

```
notebooks/
    week1_eda.ipynb                  — EDA, LEIE join, 5 plots
    week2_feature_engineering.ipynb  — 37 features
    phase3_model_training.ipynb      — XGBoost + MLflow
    phase4_shap.ipynb                — SHAP explainability

scripts/
    feature_engineering.py           — full feature pipeline
    deploy.sh                        — AWS deployment

app.py                               — FastAPI app
Dockerfile                           — Lambda container
docs/features.md                     — feature dictionary
```

---

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Data goes in `data/raw/` — see notebook comments for download links. Raw data is gitignored.

---

## Data

- **CMS Medicare Part D 2022** — 26M rows, provider-drug level. Public dataset from data.cms.gov.
- **OIG LEIE** — List of Excluded Individuals/Entities. Ground truth fraud labels. Updated monthly at oig.hhs.gov.

Note: EDA and feature engineering run on a sampled subset locally. Full pipeline designed for a Spark cluster.
