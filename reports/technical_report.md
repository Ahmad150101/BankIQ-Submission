# Bank Marketing — Customer Subscription Prediction

An-Najah National University · Computer Engineering · Data Mining & Machine Learning

## 1. Decision and dataset

The prototype supports marketing staff deciding whether to prioritize a scheduled term-deposit call. The prediction is made immediately before that call. The channel and planned day/month are assumed known, and the campaign contact count includes the imminent attempt. In a deployment, populate these fields from the scheduling system. Previous campaign fields come from records available before the current campaign. Completed call duration is excluded. A false positive consumes a contact opportunity and may inconvenience the customer. A false negative misses a potential subscription. The experiment uses illustrative cost units of 1 and 3, respectively, and also examines ratios of 1:1 and 1:5.

Source: Moro, Rita and Cortez, Bank Marketing, UCI Machine Learning Repository, DOI 10.24432/C5K306, CC BY 4.0. [Dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing).

| Fields | Type and meaning |
|---|---|
| age, job, marital, education | Age in years, occupation, marital status, educational attainment |
| default, balance, housing, loan | Credit default flag, average yearly balance in euros, housing loan and personal loan flags |
| contact, day, month | Contact channel, contact day of month, contact month |
| campaign | Current campaign contacts including the current scheduled attempt |
| pdays, previous, poutcome | Days since previous campaign contact, prior campaign contact count, previous campaign outcome |
| duration | Completed call length in seconds, excluded from prediction |
| y | Subscription outcome, yes is positive |

## 2. Data audit and protocol

The original EDA notebook covers missingness, duplicates, imbalance, boxplots, IQR flags, and associations. The reproducible audit in `experiments/dataset.json` records the input hash, row and column counts, label distribution, unknown values, and IQR counts. The dataset has 45,211 rows, 17 columns and 5,289 positive outcomes (11.70%). Accuracy alone can reward predicting the majority for everyone. The audit found zero full-row duplicates and zero actual nulls. Unknown is an observed category, including 36,959 previous outcomes and 13,020 contact channels. Missing categories introduced in robustness experiments use a dedicated sentinel and the encoder tolerates unseen categories. The special `pdays=-1` value represents no previous contact and is excluded when computing the exploratory IQR bounds. Its value remains in model input. IQR flags alone do not justify removing observations, particularly with financial tails or zero-heavy counts. For example, 4,729 balances and 8,257 previous-contact counts were flagged.

We use the original stratified 80/20 split with seed 42. The historical notebook evaluated initial and tuned models on this same holdout. It has prior exposure and cannot provide an independent external validation. Three shuffled stratified development folds are shared by every model and controlled comparison. Fitting includes imputation, scaling where appropriate, encoding, and PCA when enabled. F1 at threshold 0.5 ranks bounded grids. Reusing development folds after tuning can make the operating-point estimate optimistic. All five model configurations and operating thresholds are saved before the holdout scoring loop. No decisions are revised from holdout scores. Random row splitting cannot rule out repeated-customer overlap or support a claim of prospective performance because customer IDs and a complete time key are unavailable.

The original notebook corrected its categorical dtype selection after building the transformer. The new implementation explicitly enumerates numerical fields and derives the remaining columns as categorical. Ordinary SMOTE after one-hot encoding interpolates indicator values and can generate unrealistic category combinations. We use no resampling and directly compare class weighting for Logistic Regression. SMOTENC would preserve categorical values during generation but was outside the executed grid. The original notebooks, dataset and two legacy estimators remain available for historical comparison.

## 3. Models and scratch verification

DummyClassifier predicts the majority. Logistic Regression gives a linear decision rule in the transformed features. The Decision Tree can model interactions with splits whose depth affects generalization. Random Forest averages many trees, trading compute and interpretability for smoother estimates. Euclidean KNN predicts by local voting and is sensitive to scale. Gaussian Naive Bayes provides a fast generative baseline but approximates one-hot columns as Gaussian and assumes conditional independence, which is implausible for mutually exclusive indicators.

The scratch KNN stores the fitted arrays, computes Euclidean distance, stable-sorts neighbors, and counts votes. Equal distances retain training order and equal votes choose the lower class. For training points 0, 2, 3, 10 with labels 0, 1, 1, 0, predicting 2.5 at K=3 yields distances 2.5, 0.5, 0.5, 7.5. The closest three vote 1, 1, 0. The fixed stratified sample compares 2,000 training and 400 validation rows using identical fitted preprocessing and K=5. A subset avoids repeated full pairwise distance computation. The agreement and discrepancy indices are recorded in `scratch.json`. Library distance ties at the K boundary can use a different ordering.

## 4. Controlled experiments and model complexity

The scaling experiment holds K=15, encoding, folds and classifier constant. Scaling prevents variables measured in larger units, especially balance, from dominating Euclidean distance. A tree compares ordered values at splits, so the tree pipelines use unscaled numerics. The PCA experiment compares the scaled K=15 pipeline against 15 PCA components fitted separately in each fold. PCA compresses linear variance and may remove low-variance directions useful for identifying subscribers. Fold-level explained variance and timings appear in `controlled.csv`.

The depth curve holds minimum leaf size at one. The K curve holds preprocessing and the voting rule fixed. Both include training and validation F1 so that a low score on both partitions can be distinguished from a large generalization gap. `grid_search.csv` includes each parameter setting, fold scores, timings and lower-scoring candidates. See the results supplement for the observed directions and magnitudes.

## 5. Operating point and robustness

Development out-of-fold scores were swept over thresholds 0.01 through 1.00. For each candidate the policy minimizes (FP + 3 FN) divided by the number of development examples, with ties resolved using F1 then threshold. Model choice compares these development operating costs and then F1, while reporting recall, precision and ROC-AUC. The baseline is held at its majority prediction. Sensitivity, precision/recall/F1 curves, and empirical reliability data are saved separately. Brier loss assesses squared probability error. There is no fitted calibration model, so the app presents a score and the operating threshold.

After freezing the configuration, the selected model faces three offline scenarios. Missingness independently masks 10% of cells. Numeric error adds zero-mean Gaussian noise to age and balance with standard deviation 10% of each development feature's standard deviation. The change in contact mix doubles the sampling weight of cellular contacts in a fixed-size bootstrap. The first two are artificial perturbations, and the third represents a hypothetical channel mix change. A resampled mixture changes both group shares and outcome prevalence and has repeated rows. It is a stress exercise on the historical holdout. It does not estimate the causal effect of changing channels.

## 6. Results and limits

The [measured results](results.md) form the results section of this report. The full holdout comparison includes confusion counts, accuracy, precision, recall, F1, ROC-AUC, and Brier loss. The plots include ROC curves and per-model confusion matrices. A recommendation to call is a model-based prioritization signal and does not measure the incremental effect of the call. The historical single-institution data may not represent current customers or other institutions. Age, education and occupation may encode demographic differences. A future deployment would require an independent prospective evaluation, subgroup monitoring, verified scheduling data, privacy review, and operational cost estimates.

![Holdout ROC curves](experiments/roc.png)

![Holdout confusion matrices](experiments/confusion_matrices.png)

## 7. Reproduction and application

Previous-campaign inputs follow the dataset conventions. Zero recorded previous contacts requires `pdays=-1` and an `unknown` outcome. A positive previous-contact count requires a nonnegative elapsed day count and permits any recorded outcome, including `unknown`. The dataset audit found 36,954 no-contact rows and 8,257 prior-contact rows, including five with an unknown outcome. The form accepts every observed combination of these field categories and treats the sentinel as a recorded absence of prior contact.

Create and activate a Python 3.13 environment from the project root using the
[README setup instructions](../README.md), then install the listed requirements.

```text
python -m pip check
python src/check_science.py
python src/check_application.py
python -m streamlit run app/app.py --server.port 8501
```

To reproduce training and evaluation, run `python src/run_experiments.py` in a separate project copy. The historical notebooks are optional reading, and rerunning their final cells overwrites legacy models. The script exports the versioned bundle, study tables, and figures. In the app, enter the pre-call details on Customer Prediction, submit, and open Prediction Result. Model Performance reads the holdout table generated by the script.

## 8. Individual contributions

- Ahmad Janem (12323838), confirmed 50%: final leakage-aware preprocessing and model comparison, NumPy KNN and library verification, controlled experiments, final evaluation and model selection, application enhancements, verification, and reproducibility preparation.
- Mostfa Salah (12324676), confirmed 50%: initial dataset analysis, the original preprocessing notebook, initial feature preparation and class-imbalance treatment, initial training and tuning of four classifiers, original saved models, and the initial Streamlit application.

Both students confirmed this allocation and are responsible for verifying, explaining, and reproducing the work. See [the contribution statement](../CONTRIBUTIONS.md) for details.

## Optional demonstration features

Batch CSV scores validated records using the frozen pipelines and their saved thresholds.
The threshold simulator displays measured development results and illustrative costs while
leaving the deployed threshold fixed. The KNN laboratory uses the existing NumPy implementation
on six synthetic two-dimensional points, separate from the production KNN configuration.
