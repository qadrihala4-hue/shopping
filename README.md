# Online Shopper Purchase Prediction — Machine Learning Decision Support System

## Project objective
Predict whether an e-commerce browsing session ends in a purchase (`Revenue=True`) using a binary classification system. The model is intended as decision support for understanding session-level purchase intention, not as the sole basis for customer decisions.

## Dataset
**Online Shoppers Purchasing Intention Dataset**, UCI Machine Learning Repository, dataset ID 468, DOI: https://doi.org/10.24432/C5F88Q. It contains 12,330 sessions, 17 input features and the binary target `Revenue`. UCI reports 10,422 negative and 1,908 positive sessions and no missing values. Cite: Sakar, C. & Kastro, Y. (2018), UCI Machine Learning Repository. License: CC BY 4.0; retain attribution.

The first run downloads the dataset using `ucimlrepo`. Internet is required only for this first download. The downloaded CSV is saved in `data/`.

## Requirements
- Python 3.10 or newer
- Install dependencies: `pip install -r requirements.txt`

## Run the project
From this folder:

```bash
pip install -r requirements.txt
python src/train.py
streamlit run app.py
```

The training script creates a fixed stratified 60% train / 20% validation / 20% test split. Preprocessing is fitted only on the training partition. Validation is used for model selection and threshold selection. The test set is evaluated once at the end and is not used for tuning.

## Models
- Majority-class baseline
- Logistic Regression
- K-Nearest Neighbors (scikit-learn)
- Decision Tree
- Random Forest
- Gaussian Naive Bayes
- Support Vector Machine (SVM)

The required from-scratch component is a NumPy KNN implementation in `src/knn_from_scratch.py`. The training script compares it with scikit-learn KNN using the same encoded training and validation arrays.

## Required experiments implemented
1. Raw vs standardized numerical inputs for KNN.
2. All encoded features vs top-10 features selected with `SelectKBest` (selection fitted on training data).
3. All encoded features vs PCA retaining 95% variance.
4. KNN hyperparameter tuning with 5-fold stratified cross-validation; decision-tree depth comparison to illustrate under/overfitting.
5. Robustness tests using copies of validation data with 5% missing values and small numeric noise.
6. Validation-threshold selection using F1; final evaluation reports Accuracy, Precision, Recall, F1, ROC-AUC and confusion matrix.

## Output files
All experiment tables, metrics, plots and trained model are generated under `results/` and `models/` after running `src/train.py`. Do not invent results before running the script. Include the generated CSV/JSON tables and plots in the final report.

## Important methodological limitation
Some variables such as `PageValues`, bounce rate and exit rate are session-level analytics that may only be fully known after a session has progressed or ended. This dataset therefore supports session-level retrospective prediction; it does not prove that all features are available at the beginning of a visit. Discuss this limitation in the report and defense.

## AI-use disclosure
Suggested disclosure (adapt to the university's required format): “Generative AI tools were used to assist with project planning, code drafting, debugging support, and report organization. The students reviewed, executed, validated, and are responsible for all submitted code, analyses, and interpretations.” Only claim validation after you have actually run and checked the outputs.

## GitHub version control and collaboration
Git and GitHub were used during the project for source-code version control and team collaboration. Both team members, Rama Ahmed Masri and Hala Ammar Qadri, contributed to the GitHub repository and made commits to record their work and track project changes.
