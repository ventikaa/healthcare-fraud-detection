# Feature Dictionary — Healthcare Fraud Detection

**Total features:** 32  
**Total providers:** 370,120  
**Fraud rate:** 0.0357%  

---

| # | Feature | Description |
|---|---|---|
| 1 | `total_claims_sum` | Total claims filed across all drugs |
| 2 | `total_claims_mean` | Mean claims per drug |
| 3 | `total_claims_std` | Std dev of claims across drugs |
| 4 | `total_claims_max` | Max claims for a single drug |
| 5 | `total_day_supply_sum` | Total days of drug supply prescribed |
| 6 | `total_day_supply_mean` | Mean day supply per drug |
| 7 | `total_day_supply_std` | Std dev of day supply across drugs |
| 8 | `total_drug_cost_sum` | Total drug cost across all drugs |
| 9 | `total_drug_cost_mean` | Mean drug cost per drug |
| 10 | `total_drug_cost_std` | Std dev of drug cost across drugs |
| 11 | `total_drug_cost_max` | Max cost for a single drug |
| 12 | `unique_drugs` | Number of distinct drugs prescribed |
| 13 | `total_drug_rows` | Total drug-level records for this provider |
| 14 | `opioid_claim_count` | Number of opioid drug claims |
| 15 | `avg_cost_per_claim` | Total drug cost / total claims |
| 16 | `avg_days_per_claim` | Total day supply / total claims |
| 17 | `cost_to_claims_ratio` | Drug cost relative to claim volume |
| 18 | `cost_per_day` | Drug cost per day of supply |
| 19 | `drugs_per_claim` | Unique drugs / total claims |
| 20 | `opioid_claim_rate` | Opioid claims / total drug rows |
| 21 | `cost_variability` | Std / mean of drug cost — billing consistency |
| 22 | `claim_variability` | Std / mean of claims — volume consistency |
| 23 | `dev_cost_per_claim` | % deviation from specialty median cost per claim |
| 24 | `dev_total_claims` | % deviation from specialty median claim volume |
| 25 | `dev_drug_cost` | % deviation from specialty median drug cost |
| 26 | `dev_unique_drugs` | % deviation from specialty median drug diversity |
| 27 | `dev_opioid_rate` | % deviation from specialty median opioid rate |
| 28 | `is_opioid_prescriber` | 1 if provider prescribed any opioid |
| 29 | `is_high_opioid_rate` | 1 if >20% of claims are opioid-related |
| 30 | `opioid_cost_ratio` | Estimated share of cost from opioid prescriptions |
| 31 | `specialty_fraud_rate` | Mean fraud rate of providers in this specialty |
| 32 | `specialty_provider_count` | Number of providers in this specialty |
