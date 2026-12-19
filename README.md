# BankIQ — Bank Marketing Customer Subscription Prediction

## Submission repository context

This public repository is the official BankIQ submission repository. It
consolidates the previously developed and completed project into a new
submission integration history, with the instructor's approval. The integration
commits record when the students imported their confirmed responsibility
packages; they do not represent the original dates on which the project
components were developed.

The original development repository and its authentic history remain preserved
separately in the private
[Ahmad150101/BankIQ](https://github.com/Ahmad150101/BankIQ) repository, with
access retained for the two project students. The private repository is the
development-history record; this public repository is the official submission
record. No model was retrained and no measured result was changed for this
integration.

Data source: UCI Bank Marketing dataset (DOI: 10.24432/C5K306, CC BY 4.0).
The accompanying [data dictionary](data/raw/bank-names.txt) cites S. Moro,
R. Laureano and P. Cortez (2011), *Using Data Mining for Bank Direct Marketing:
An Application of the CRISP-DM Methodology*, ESM 2011, pp. 117–121.

A Streamlit decision-support prototype for prioritizing scheduled bank marketing calls. The selected Random Forest uses a score threshold of 0.24. Scores are uncalibrated.

## Students and responsibility allocation

| Student | GitHub | Confirmed responsibility |
|---|---|---:|
| Ahmad Janem | [@Ahmad150101](https://github.com/Ahmad150101) | 50% |
| Mostfa Salah | [@Mustafa-Salah1](https://github.com/Mustafa-Salah1) | 50% |

Both students confirmed this equal allocation. The detailed division of work is
recorded in [CONTRIBUTIONS.md](CONTRIBUTIONS.md).

| Path | Purpose |
|---|---|
| `data/raw/` | Original UCI data and data dictionary |
| `notebooks/` | Historical EDA and preprocessing notebooks. The latter can overwrite legacy models if run. |
| `src/run_experiments.py` | Final reproducible training and evaluation entry point |
| `src/knn_numpy.py` | NumPy KNN implementation |
| `src/check_application.py` | Lightweight Streamlit AppTest checks |
| `models/` | Versioned application bundle and legacy models |
| `reports/` | Methodology, measured results, figures, experiment log and checkpoint |
| `app/app.py` | Streamlit entry point |

## Optional features

In **Customer Prediction → Batch CSV**, download the synthetic template, upload
up to 2,000 records (1 MiB), choose a saved model, and export scored valid rows.
Blank feature values use the fitted imputers. Extra fields, including identifiers,
`duration`, and `y`, are ignored. Invalid rows are listed by logical CSV row number.
Use synthetic data for demonstrations. Uploaded records are processed in the session.

In **Charts → Threshold analysis**, explore measured development thresholds and
illustrative costs. Deployment remains at the frozen Random Forest threshold of
0.24. **Charts → KNN laboratory** demonstrates nearest neighbors and vote ties on
synthetic points using the original NumPy implementation.

## Setup, test and launch

From the project root, create a Python 3.13 virtual environment named `.venv`.
On Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

With the environment active:

```text
python -m pip install -r requirements.txt
python -m pip check
python src/check_science.py
python src/check_application.py
python -m streamlit run app/app.py --server.port 8501
```

Open http://localhost:8501. BankIQ's sidebar Appearance control switches between Light and Dark for the current session. Testing and launch require `models/bank_marketing_v1.joblib` and the experiment tables. A lightweight review ZIP may omit the model bundle.

To reproduce the study, run the following command in a separate project copy. It trains the candidates and replaces the generated bundle and experiment outputs in that copy. The historical notebooks are optional reading.

```text
python src/run_experiments.py
```

See the [technical report](reports/technical_report.md) for the historical holdout limitation, operating-cost assumptions, and confirmed individual contributions.
