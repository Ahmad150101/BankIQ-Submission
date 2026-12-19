# Project checkpoint

- Audited original notebooks: retain EDA and the stratified split. Historical test scores were inspected repeatedly. The notebook corrects categorical column detection after constructing the transformer, and ordinary SMOTE after one-hot encoding can create fractional categories.
- Original models and notebooks are retained as historical artifacts.
- New protocol: seed 42, historical 80/20 split, three shared development folds, frozen configuration before holdout scoring.
- Completed the dataset audit, five models and baseline, scratch KNN, controlled experiments, CV grids and complexity curves, operating-cost sensitivity, calibration diagnostics, frozen holdout evaluation, and all three robustness scenarios.
- Selected Random Forest at 0.24 on development data. Bundle: `models/bank_marketing_v1.joblib`.
- Verified model reloads and missing inputs, five app pages and all five prediction paths. Dependency check passed.
- Tables and figures: `reports/experiments/`. Narrative: `technical_report.md`, `results.md`, and `experiment_log.md`.
- Remaining student work: complete truthful contribution statements and approve the report for submission.
- Targeted review follow-up: documented K=1 threshold ties, added anonymized frozen-model error examples, clarified contact recommendations and scheduled fields, added previous-campaign validation and fresh environment instructions in README.
- BankIQ presentation: branded five-page interface, session-scoped appearance, and visualizations backed by saved results. AppTest covers saved values, both recommendation states and all prediction paths. Dashboard inspected in both appearances at localhost:8501.
- Optional demonstration features: local batch CSV scoring, measured development threshold simulator, and synthetic NumPy KNN laboratory. Frozen artifacts remain unchanged.
