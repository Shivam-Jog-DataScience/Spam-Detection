# Project POV Report: SMS Spam Detection

## 1. Why This Project Exists
SMS spam is a high-friction user problem: it wastes attention, adds fraud risk, and degrades trust in messaging channels.  
This project treats spam detection as a decision system, not just a classifier. The goal is to deliver:

1. Interpretable exploratory insights
2. Reliable baseline model performance
3. Operational threshold guidance for real-world tradeoffs

## 2. Dataset Snapshot

- Source file: `spam.csv`
- Total messages: `5,572`
- Ham: `4,825` (`86.59%`)
- Spam: `747` (`13.41%`)
- Exact duplicate messages: `415` (important for leakage-aware evaluation)

## 3. Visual Evidence From Analysis

### Class Imbalance
![Class Distribution](outputs/class_distribution.png)

### Message Length Difference (Spam Tends Longer)
![Message Length Distribution](outputs/message_length_distribution.png)

### Structural Signals by Class
`has_digit`, `has_url_hint`, `has_promo_term`, and `has_allcaps_token` are much more frequent in spam.

![Feature Rates by Class](outputs/feature_rates_by_class.png)

### Model Behavior and Decision Quality
![Confusion Matrix Raw Split](outputs/confusion_matrix_raw_split.png)
![Confusion Matrix Deduped Split](outputs/confusion_matrix_dedup_split.png)
![Confusion Matrix Deduped Best F1](outputs/confusion_matrix_dedup_best_f1.png)
![Precision Recall Curve](outputs/precision_recall_curve_dedup.png)
![Threshold Tradeoff](outputs/threshold_tradeoff_dedup.png)

## 4. Modeling Results (What Matters)

| Setup | Threshold | Spam Precision | Spam Recall | Spam F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Raw random split | 0.50 | 0.9452 | 0.9262 | 0.9356 | 0.9898 |
| Deduped random split | 0.50 | 0.8810 | 0.8672 | 0.8740 | 0.9833 |
| Deduped best-F1 | 0.6949 | 0.9725 | 0.8281 | 0.8945 | 0.9833 |
| Deduped high-precision | 0.7855 | 0.9806 | 0.7891 | 0.8745 | 0.9833 |

POV takeaway:

1. Raw split overestimates quality due to template duplicates.
2. Deduped split is a more realistic estimate.
3. `0.6949` is the best F1 operating point.
4. `0.7855` is better when false positives are costly.

## 5. Recommendation for Use

Use the model as a risk-scoring layer:

1. Score incoming messages with `artifacts/spam_detector_tfidf_logreg.joblib`
2. Apply threshold by business objective
3. Route borderline cases for secondary checks or review
4. Retrain periodically with fresher messages to address language drift

## 6. Deliverables

- Notebook: `notebooks/spam_detection_eda_modeling.ipynb`
- Automated pipeline: `scripts/spam_analysis_pipeline.py`
- Metrics and plots: `outputs/`
- Deployable model + config: `artifacts/`

## 7. Reproduce

```bash
python -m pip install -r requirements.txt
python scripts/spam_analysis_pipeline.py
```

Open `notebooks/spam_detection_eda_modeling.ipynb` for interactive exploration.
