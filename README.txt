Spam Detection Project - Code Explorer Guide
===========================================

Purpose
-------
This file explains the code layout, execution flow, and how to run or extend the project quickly.

Project Structure
-----------------
- spam.csv
  Input dataset with two columns: Category, Message

- scripts/spam_analysis_pipeline.py
  Main production-style analysis and modeling pipeline

- notebooks/spam_detection_eda_modeling.ipynb
  Interactive notebook using the same pipeline functions

- outputs/
  Generated EDA charts, confusion matrices, threshold plots, and CSV/JSON reports

- artifacts/
  Saved model (.joblib) and inference configuration (.json)

- requirements.txt
  Python dependencies


How The Pipeline Works (scripts/spam_analysis_pipeline.py)
---------------------------------------------------------
Entry point:
- main()
  Orchestrates all steps end-to-end.

Core configuration:
- RANDOM_STATE
  Reproducibility for train/test splits and model behavior.

- PROMO_PATTERN, URL_PATTERN, ALL_CAPS_PATTERN
  Regex feature templates used to engineer interpretable indicators.

Data and feature preparation:
- load_data(csv_path)
  Reads CSV, normalizes column names, keeps only ham/spam labels, builds binary target.

- add_text_features(df)
  Adds interpretable handcrafted features:
  char_count, word_count, has_digit, has_url_hint, has_promo_term, has_allcaps_token, exclamation_count.

EDA and reporting:
- save_dataset_summary(df, out_dir)
  Stores dataset size, class counts, and duplicate statistics.

- make_eda_plots(df, out_dir)
  Saves:
  class_distribution.png, message_length_distribution.png, feature_rates_by_class.png.
  Note: seaborn is optional; matplotlib fallback is implemented.

- top_ngrams(df, out_dir, label, ngram, top_k)
  Exports top n-grams by class to CSV.

Modeling and evaluation:
- build_pipeline()
  TF-IDF (1-2 grams) + LogisticRegression(class_weight='balanced').

- train_and_evaluate(df, name, dedupe)
  Trains model, supports dedupe-safe evaluation split.

- evaluate_at_threshold(y_true, prob_spam, threshold)
  Computes precision, recall, F1, ROC-AUC at an operating threshold.

- tune_threshold(y_true, prob_spam)
  Finds:
  best_f1 threshold and high_precision threshold.

Visualization of model quality:
- plot_confusion(...)
  Writes confusion matrix images.

- plot_threshold_curves(...)
  Writes precision-recall curve and threshold tradeoff plot.

Model interpretation and export:
- save_top_coefficients(pipeline, out_dir)
  Writes strongest spam and ham predictive terms from model coefficients.

- joblib.dump(...)
  Saves deployable model to artifacts/spam_detector_tfidf_logreg.joblib.

- inference_config.json
  Stores recommended thresholds and metadata needed at inference time.


How To Run
----------
1) Install dependencies
   python -m pip install -r requirements.txt

2) Run full pipeline
   python scripts/spam_analysis_pipeline.py

3) Open notebook (optional deep-dive)
   notebooks/spam_detection_eda_modeling.ipynb


Expected Outputs
----------------
Key files after running:
- outputs/model_comparison.csv
- outputs/threshold_recommendations.json
- outputs/confusion_matrix_*.png
- outputs/precision_recall_curve_dedup.png
- artifacts/spam_detector_tfidf_logreg.joblib
- artifacts/inference_config.json


How To Use The Trained Model
----------------------------
Load model and score text messages:

1) Load with joblib
   model = joblib.load("artifacts/spam_detector_tfidf_logreg.joblib")

2) Predict probability
   prob = model.predict_proba(["your message here"])[0, 1]

3) Apply threshold
   Use default 0.5, or recommended thresholds from artifacts/inference_config.json


Extending The Project
---------------------
- Add newer labeled SMS data and retrain (language drift handling).
- Replace random split with time-based split if timestamps are available.
- Add calibration and cost-sensitive threshold optimization per business KPI.
- Wrap prediction into an API endpoint or batch scoring script.
