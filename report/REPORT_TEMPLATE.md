# Machine Learning Decision Support System: Online Shopper Purchase Prediction

**Course:** Data Mining & Machine Learning  
**Institution:** An-Najah National University  
**Students:** [Student 1] and [Student 2]  
**Date:** [Submission date]

## Abstract
This project develops a binary classification decision-support prototype to estimate whether an e-commerce browsing session will end in a purchase. The Online Shoppers Purchasing Intention Dataset from the UCI Machine Learning Repository is used. The workflow includes data understanding, preprocessing, leakage-aware stratified splitting, comparison of multiple classifiers, a NumPy KNN implementation from scratch, controlled experiments, evaluation and a Streamlit interface. Quantitative findings must be inserted from the generated experiment outputs after execution.

## 1. Problem definition and intended user
Describe the business decision, intended user (e-commerce analytics/marketing team), positive class (`Revenue=True`), negative class, and the relative costs of false positives and false negatives. Explain why recall and precision both matter.

## 2. Dataset and data understanding
Source: Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q. Report row/feature counts, target distribution, feature meanings, data types, missing values, duplicates, outlier checks and potential leakage risks. Include `results/class_distribution.png`.

## 3. Methodology
Explain the fixed stratified 60/20/20 split, training-only preprocessing, categorical one-hot encoding, numerical imputation/scaling, and why the test set is held untouched. Describe the baseline and all classifiers. Explain the NumPy KNN distance/voting implementation and its comparison with library KNN.

## 4. Controlled experiments
Insert the generated tables from `results/`: `experiment_scaling.csv`, `experiment_feature_selection.csv`, `experiment_pca.csv`, `knn_tuning.json`, `experiment_tree_depth.csv`, `experiment_robustness.csv`, and `knn_from_scratch_verification.csv`. Explain what each result means; do not merely paste numbers.

## 5. Model comparison and final evaluation
Use `validation_model_comparison.csv` for model selection rationale. Report the single final test evaluation from `final_test_metrics.json`, `classification_report.csv` and `confusion_matrix.csv`. Include the validation threshold and explain its trade-off. Include `model_comparison.png` and the confusion matrix.

## 6. Application
Describe the Streamlit inputs, output, model score, selected threshold and intended decision-support use. Include screenshots of the running application.

## 7. Error analysis, limitations and ethics
Discuss class imbalance, false positives/false negatives, threshold dependence, representativeness, possible temporal/distribution shift, and session variables that may only be known after browsing has progressed. State that model scores are not calibrated probabilities unless calibration is separately tested. Do not use the prototype as the sole basis for customer-level decisions.

## 8. Conclusion and future work
Summarize observed findings from the actual results and suggest improvements supported by evidence.

## References
Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q.

## AI-use disclosure
Describe exactly how AI assistance was used and what the students independently checked, ran, modified and understood. Follow the instructor's disclosure requirements.
