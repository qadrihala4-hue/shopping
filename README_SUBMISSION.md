# Online Shopper Purchase Prediction — Submission Guide

## Team
- Rama Ahmed Masri
- Hala Ammar Qadri
- Instructor: Dr. Bashar Tahaineh
- Contribution: equal

## Contents
- `app.py`: Streamlit prediction interface
- `src/train.py`: reproducible training and experiment pipeline
- `src/knn_from_scratch.py`: NumPy KNN implementation
- `data/`: dataset used by the run
- `models/`: saved preprocessing pipeline and selected model
- `results/`: actual metrics, experiment tables, and plots
- `report/Online_Shopping_Technical_Report.docx`: updated technical report
- `results/experiment_log.csv`: experiment log generated from recorded experiment tables
- `evidence/`: screenshots from the successful Colab application run
- `INDIVIDUAL_CONTRIBUTION.md`: equal-contribution statement
- `UNSUCCESSFUL_TRIALS_NOTE.md`: transparent note on available failed-run evidence

## Run locally
Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
python src/train.py
streamlit run app.py
```

The training script may download the UCI dataset on first run; internet is required for that download.
The saved model can be used by the Streamlit app after training.

## Important interpretation notes
- The positive purchase class is the minority class; do not rely on accuracy alone.
- The displayed model score is uncalibrated and must not be described as a guaranteed probability.
- Some session features, particularly `PageValues`, may only be available after a session has progressed.
- The illustrative false-negative / false-positive costs are assumptions, not measured business costs.
- The Colab-hosted Streamlit app is temporary, not a permanent public website.

## GitHub version control and collaboration
Git and GitHub were used during the project for source-code version control and team collaboration. Both team members, Rama Ahmed Masri and Hala Ammar Qadri, contributed to the GitHub repository and made commits to record their work and track project changes.

The `.git` directory included in this ZIP is a local snapshot created during submission preparation; it is not a copy of the GitHub repository's full commit history.
