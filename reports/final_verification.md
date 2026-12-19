# BankIQ submission candidate verification

Verified on 2026-12-11 with Python 3.13.17. The separately prepared academic report and student details require final approval.

## Executed checks

- [x] Parsed all five Python files with `ast.parse`, ran `pip check` and checked the Git diff for whitespace errors.
- [x] Ran `src/check_science.py`. The source SHA-256 and dimensions (45,211 × 17) match the audit. The seeded stratified split reproduces the exact 9,043 holdout indices. The five saved pipelines use the same 15 feature names and exclude duration.
- [x] Recomputed all saved holdout metrics, confusion counts and illustrative cost for each fitted model by inference, and reproduced the majority baseline from the development majority. All matched. Random Forest at 0.24 yields accuracy 86.91%, precision 44.86%, recall 51.98%, F1 48.16% and ROC-AUC 79.83%.
- [x] Ran `src/check_application.py`. All pages, five prediction paths, both recommendation states, repeated submissions, numeric/categorical input schema, saved performance table and theme persistence passed. The tests reject contradictory campaign records and February 30, accept February 29 and accept the observed unknown-outcome case.
- [x] Opened each page on localhost in Light and Dark at 694 and 1280 pixels. Verified navigation, prediction submission and visible dashboard donut, recommendation gauge and Plotly toolbars. This was a browser smoke check, not a formal accessibility or cross-browser audit.
- [ ] A fresh installation of the dependency set was not performed. Tests use the existing verified Python 3.13 environment.

## Artifact inspection and limits

The saved NumPy KNN comparison records agreement on 400 validation samples. The controlled scaling/PCA table, three-fold hyperparameter grid and training/validation scores, 100-point threshold sweeps, and clean/perturbed robustness table were checked as existing artifacts. Those experiments were not repeated. The holdout has historical exposure, contact costs are illustrative, and scores are uncalibrated. Matplotlib reported a font-cache write warning during the inference check and completed successfully.

Changes cover `app/app.py`, `app/bankiq.css`, `.streamlit/config.toml`, both verification scripts, README, the ignore rules and this report. The earlier native-control corrections are included. See the package's Git summary for the exact submission commit and history.

## Verify and launch

From the project root after installing `requirements.txt` into Python 3.13, run:

```powershell
python -m pip check
python src/check_science.py
python src/check_application.py
python -m streamlit run app/app.py --server.port 8501
```

Open http://localhost:8501. README describes how to reproduce the full study separately from these checks.

## Enhanced candidate verification

- Passed Python syntax checks, `pip check`, and the inference-only scientific check. All five holdout models and the baseline still match the saved results.
- Extended AppTest passed the original five pages and the optional workflows. A mixed synthetic CSV checked schema rejection, invalid row reporting, blank-value inference, unused columns, ranking, single-row score agreement, export sanitization and reset.
- The simulator matched saved development metrics at 0.10, 0.24 and 0.55; reset returned to 0.24 and the saved deployment threshold remained 0.24.
- The KNN lab confirmed the class-0 tie, class-1 majority, sorted distances and reset after changing coordinates and K.
- Opened all three new panels in the browser in Light and Dark. CSV upload and scoring were exercised by AppTest.
- No project model was fitted or rewritten. The original submission candidate stays available as a backup.
