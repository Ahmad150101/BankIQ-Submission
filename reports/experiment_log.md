# Experiment log

| Trial | Outcome |
|---|---|
| Legacy model load with scikit-learn 1.10.0 | Failed in Tree deserialization. Resolved in the previous environment task by using 1.9.1. |
| Historical one-hot plus SMOTE | Original notebook preserved. Fractional categorical vectors and prior holdout exposure motivated a protocol change. SMOTENC was considered and not executed. |
| Majority baseline | Fits and scores successfully, but F1 and recall are zero. |
| Development model grids | All candidates ran. Losing settings, timings and per-fold scores are in `experiments/grid_search.csv`. |
| KNN, raw numerical scale | Completed with weak F1 (.075). |
| KNN, scaled numerical features | Completed with higher F1 (.243) at matched K=15. |
| KNN, PCA(15) | Completed with lower F1 (.179) and longer scoring time than scaled full features. |
| Scratch KNN verification | Manual result correct and 400/400 library agreement. |
| Complexity curves | Unlimited depth and K=1 created large generalization gaps. K=75 gave poor training and validation F1. |
| Threshold and cost sensitivity | RF selected at .24 from development with FP:FN 1:3. Configuration saved before holdout scoring. |
| Holdout and stress tests | Completed. Reports and tables record all metrics. |
| Matplotlib font cache | Sandbox denied the cache write. Matplotlib rendered the experiment figures and the training run exited successfully. |
| Application tests | AppTest passed all five pages and predictions for all five deployable classifiers. |
| Targeted academic review | Inference on the saved holdout verified binary K=1 scores and identical decisions at all 100 thresholds. The frozen Random Forest and the existing seeded missingness scenario produced six anonymized illustrative cases. No fitting was performed. |
| Targeted application review | AppTest passed all five pages and all five model paths, rejected three inconsistent input cases, accepted prior contacts with an unknown outcome, and verified both recommendation messages. |
| BankIQ presentation verification | AppTest checked both appearances, all pages and prediction paths, validation, saved metric equality, and chart elements. Browser inspection confirmed both dashboard appearances and identified narrow metric cards, which were reflowed. |
| Enhanced candidate verification | Inference-only scientific check reproduced saved holdout metrics. AppTest covered batch CSV, simulator and NumPy demo; the three panels were opened in both browser themes. |
