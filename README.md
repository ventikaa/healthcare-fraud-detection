# Healthcare Claims Fraud Detection

End-to-end ML pipeline for detecting fraudulent Medicare Part D prescribers. Uses CMS public data cross-referenced against the OIG exclusions list to flag providers for investigation.

**Live API:** `https://0ertnm6wy2.execute-api.us-east-1.amazonaws.com`

Built a healthcare claims fraud detection pipeline from scratch over the past few weeks. Here's what it does and what I learned.

**The problem:** Medicare pays out billions in fraudulent claims every year. The OIG maintains a public list of excluded providers — but cross-referencing 26M claims rows against it manually doesn't scale.

**What I built:**

A full end-to-end ML pipeline:
- Loaded the CMS Medicare Part D 2022 dataset (26M rows) and joined it against the OIG LEIE exclusions list on NPI to create fraud labels
- Engineered 37 features per provider — claim volume stats, cost ratios, opioid prescription rates, and deviation from specialty medians (e.g. how much does this cardiologist's avg cost per claim differ from other cardiologists?)
- Trained an XGBoost classifier with scale_pos_weight to handle the heavy class imbalance (~0.5% fraud rate)
- Added SHAP explainability so every fraud flag comes with a human-readable reason — because any system used in healthcare investigations needs to be auditable
- Deployed as a FastAPI app on AWS Lambda behind API Gateway — live endpoint, 330ms cold start

**What I learned:**

1. PySpark on a MacBook with 26M rows will crash. Repeatedly. The right architecture is develop on a sample locally, run the full pipeline on a cluster. Learned this the hard way.

2. Label quality is the hardest problem. The LEIE list only contains providers who were caught. Every uncaught fraudster gets a 0 label — meaning your model is trained on noisy ground truth by definition.

3. SHAP isn't optional in healthcare ML. When you're flagging a doctor for fraud investigation, "the model said so" isn't good enough. You need to show your work.

4. MLflow makes a real difference. Being able to compare 27 hyperparameter combinations with a UI instead of print statements saved a lot of time.

GitHub: https://github.com/ventikaa/healthcare-fraud-detection
Live API: https://0ertnm6wy2.execute-api.us-east-1.amazonaws.com/health

#machinelearning #healthcareai #python #aws #xgboost
