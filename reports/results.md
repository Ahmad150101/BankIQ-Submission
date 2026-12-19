# Measured results

## Development experiments

| Candidate | Best mean CV F1 at 0.5 | OOF F1 at operating threshold | OOF cost per record |
|---|---:|---:|---:|
| Majority baseline | .000 | .000 | .351 |
| Logistic Regression | .372 | .437 | .262 |
| Decision Tree | .333 | .366 | .287 |
| Random Forest | .321 | .471 | .249 |
| KNN | .300 | .300 | .323 |
| Gaussian Naive Bayes | .397 | .403 | .275 |

The CV column averages fold F1s. The OOF column pools predictions obtained with the selected hyperparameters across the same folds. Hyperparameters were selected at 0.5 and the deployment model was selected at the cost-adjusted operating point. Naive Bayes led the first comparison, while Random Forest had the lowest development cost and higher recall (.506) than Logistic Regression (.427) with similar precision (.440 versus .449). The chosen forest uses 60 trees, unlimited depth and at least two rows per leaf. The final fit took 1.48 seconds on this run. A single tree would be easier to inspect but incurred a higher estimated cost. The full grid includes fit and scoring times, candidate parameters and fold scores.

At K=15, scaling moved validation F1 from .075 to .243. PCA with 15 components captured 87.71–87.84% of fold training variance and reduced F1 to .179. Its mean scoring time was 2.11 seconds versus 1.07 seconds with the unreduced scaled features in this run. Compression therefore reduced predictive performance and gave no observed speed advantage in this comparison. NumPy KNN matched all 400 sklearn predictions for the fixed subset, with the documented K=5 and preprocessing. That check establishes agreement for the tested samples and does not characterize all equal-distance ties.

At minimum leaf size one, Decision Tree depth 1 achieved training/validation F1 of .287/.287, versus .612/.325 at depth 16 and 1.000/.300 without a depth limit. The small early gap and weak scores indicate underfitting relative to depth 16. The unlimited tree nearly memorizes the development-fold training labels while validation worsens. For KNN, K=1 gave 1.000/.300 and K=75 gave .163/.157. K=1 shows a large generalization gap but still provided the best validation F1 in the tested KNN grid. Increasing K substantially smoothed away useful local distinctions and favored majority voting.

![Controlled KNN comparisons](experiments/controlled.png)

![Decision Tree depth](experiments/Decision_Tree_complexity.png)

![KNN neighborhood size](experiments/KNN_complexity.png)

## Threshold, calibration and holdout

The selected configuration within the KNN family uses K=1 with uniform voting. Its positive-class score is the single nearest neighbor's label, either 0 or 1. With the rule `score >= threshold`, every grid value from 0.01 through 1.00 gives identical predictions and decision costs. The main threshold sweep retains 1.00 because its tie-break prefers the highest threshold after equal cost and F1. The sensitivity table uses the first minimizing grid value, 0.01. Both values give the same decisions. Neither represents meaningful probability optimization.

With 1:1, 1:3 and 1:5 false-positive to false-negative costs, the Random Forest development thresholds were .54, .24 and .20, respectively. Lower thresholds allow more calls and trade false positives for fewer missed subscribers. The curves and all confusion counts across the threshold grid are in the experiment directory. The RF Brier loss was .083 in development and .082 on holdout. Observed and predicted frequencies for quantile bins are saved in `calibration.csv`. Brier loss measures overall probabilistic error and does not establish perfect calibration. The selected policy uses the scores for one illustrative cost ratio.

![Development threshold curves](experiments/threshold.png)

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | .50 | .883 | .000 | .000 | .000 | .500 |
| Logistic Regression | .65 | .875 | .463 | .435 | .449 | .772 |
| Decision Tree | .42 | .877 | .464 | .337 | .391 | .719 |
| Random Forest | .24 | .869 | .449 | .520 | .482 | .798 |
| KNN | 1.00 | .844 | .320 | .295 | .307 | .606 |
| Gaussian Naive Bayes | .99 | .876 | .463 | .367 | .409 | .756 |

The holdout contains 9,043 records. The selected policy identifies 550 subscribers, misses 508, incorrectly prioritizes 676 non-subscribers and correctly deprioritizes 7,309 non-subscribers. Its illustrative cost is .243 units per record versus .351 for majority-only and .257 for Logistic Regression. The baseline has higher accuracy and misses every subscriber. The historical holdout supports a retrospective comparison only.

## Robustness and error analysis

| Random Forest scenario | F1 | ROC-AUC | FN | FP | Cost per record |
|---|---:|---:|---:|---:|---:|
| Clean | .482 | .798 | 508 | 676 | .243 |
| 10% cells missing | .455 | .784 | 535 | 720 | .257 |
| Noise in age and balance | .475 | .790 | 511 | 698 | .247 |
| Cellular mix change | .489 | .791 | 561 | 771 | .271 |

Missingness caused 27 more missed subscriptions and 44 more false calls in aggregate. Numeric noise had a smaller effect. The cellular scenario increased the cellular share from 64.36% to 78.10% and observed positive prevalence from 11.70% to 13.26%. F1 rose slightly while cost and Brier loss both worsened, so higher F1 did not imply better operations under the altered mix. The counts describe aggregate scenario errors, including bootstrap repeats in the mix experiment. No policy was modified in response to these results.

The examples below were scored on the saved holdout rows using the frozen Random Forest at 0.24. The missing-input scores use the original seeded 10% cell mask. Each row is one of the first matching cases in saved holdout order, with identifiers and customer attributes omitted.

| Example | Actual subscription | Clean score | Masked score | Fields masked |
|---|---|---:|---:|---:|
| Clean false positive A | No | 0.372000 | 0.346087 | 1 |
| Clean false positive B | No | 0.450982 | 0.454951 | 1 |
| Clean false negative A | Yes | 0.048141 | 0.048141 | 0 |
| Clean false negative B | Yes | 0.060418 | 0.116971 | 3 |
| True positive became false negative | Yes | 0.260506 | 0.236312 | 3 |
| True negative became false positive | No | 0.128525 | 0.299284 | 4 |

The last two cases illustrate opposite threshold crossings. The stress mask can affect several fields simultaneously, so these examples do not isolate the effect of an individual feature.
