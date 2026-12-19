# BankIQ — Bank Marketing Decision Support

BankIQ is an academic machine-learning project for prioritizing scheduled
term-deposit marketing calls. It combines a reproducible evaluation workflow,
five fitted classifiers, a NumPy K-nearest-neighbors implementation, and a
Streamlit decision-support application.

**Official submission:**
[github.com/Ahmad150101/BankIQ-Submission](https://github.com/Ahmad150101/BankIQ-Submission)

## Submission history

This repository consolidates previously developed project components into an
instructor-approved submission integration history. Its commits record the students'
package imports and subsequent documentation refinements; they do not represent
the original development chronology. The original development history is
preserved separately. No model was retrained and no measured result was changed
to create this repository.

## Students and responsibilities

| Student | Student ID | Confirmed share | Primary responsibilities |
|---|---:|---:|---|
| Ahmad Janem | 12323838 | 50% | Final leakage-aware workflow, model comparison and selection, NumPy KNN verification, controlled and robustness experiments, application enhancements, and final verification. |
| Mostfa Salah | 12324676 | 50% | Initial data understanding and EDA, original preprocessing, feature preparation and imbalance treatment, initial classifier training and tuning, original model artifacts, and initial Streamlit application. |

The detailed confirmed allocation is recorded in
[CONTRIBUTIONS.md](CONTRIBUTIONS.md).

## Dataset and prediction task

The project uses the UCI Bank Marketing dataset: 45,211 historical campaign
records with 5,289 positive term-deposit subscriptions (11.70%). The prediction
is made before a scheduled call. Completed call duration is excluded to prevent
target leakage.

Dataset reference: S. Moro, P. Rita, and P. Cortez, *Bank Marketing*, UCI
Machine Learning Repository, DOI
[10.24432/C5K306](https://doi.org/10.24432/C5K306), CC BY 4.0. The included
[data dictionary](data/raw/bank-names.txt) cites Moro, Laureano, and Cortez
(2011), “Using Data Mining for Bank Direct Marketing: An Application of the
CRISP-DM Methodology.”

## Features

- Streamlit workflow with dashboard, prediction form, model comparison,
  threshold analysis, and project documentation.
- Five saved classifiers: Logistic Regression, Decision Tree, Random Forest,
  KNN, and Gaussian Naive Bayes.
- NumPy KNN implementation with manual and sklearn agreement checks.
- Batch CSV scoring with validation and export.
- Controlled scaling, PCA, complexity, threshold, calibration, cost-sensitivity,
  and robustness experiments.
- Saved datasets, models, holdout indices, figures, experiment tables, and
  verification scripts for reproducibility.

## Measured holdout results

The frozen historical holdout contains 9,043 records. Thresholds were selected
from development data before holdout scoring.

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Majority baseline | 0.50 | 0.883 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression | 0.65 | 0.875 | 0.463 | 0.435 | 0.449 | 0.772 |
| Decision Tree | 0.42 | 0.877 | 0.464 | 0.337 | 0.391 | 0.719 |
| Random Forest | 0.24 | 0.869 | 0.449 | 0.520 | 0.482 | 0.798 |
| KNN | 1.00 | 0.844 | 0.320 | 0.295 | 0.307 | 0.606 |
| Gaussian Naive Bayes | 0.99 | 0.876 | 0.463 | 0.367 | 0.409 | 0.756 |

Random Forest was selected using the development operating point for an
illustrative false-positive:false-negative cost ratio of 1:3. Its holdout cost
was 0.243 units per record, compared with 0.351 for the majority baseline.
Scores are uncalibrated and recommendations are prioritization signals, not
guaranteed subscriptions or causal estimates of call effectiveness.

## Installation and verification

Python 3.13 is required. From a fresh clone:

```powershell
git clone https://github.com/Ahmad150101/BankIQ-Submission.git
cd BankIQ-Submission
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python src/check_science.py
python src/check_application.py
python -m streamlit run app/app.py --server.port 8501
```

On macOS or Linux, create the environment with `python3.13 -m venv .venv`
and activate it with `source .venv/bin/activate`. Open
[http://localhost:8501](http://localhost:8501) after the server starts.

## Repository structure

| Path | Contents |
|---|---|
| `app/` | Streamlit application and CSS |
| `data/raw/` | UCI dataset and data dictionary |
| `models/` | Final application bundle and preserved legacy models |
| `notebooks/` | Original EDA and preprocessing notebooks |
| `reports/` | Technical reports, measured results, figures, and experiment records |
| `src/` | Experiment, verification, batch-scoring, and NumPy KNN scripts |

## Limitations and reproduction

The holdout has historical exposure and is not an independent external test.
The data come from one institution and may not represent current customers or
other populations. A random row split cannot rule out repeated-customer overlap,
the operating costs are illustrative, and fairness, privacy, calibration, and
prospective performance require further evaluation.

The verification scripts use saved artifacts and do not retrain models. Full
reproduction with `python src/run_experiments.py` retrains candidates and
replaces generated outputs, so run it only in a separate project copy. See
[the technical report](reports/technical_report.md) and
[measured results](reports/results.md) for methodology, provenance, and detailed
limitations.
