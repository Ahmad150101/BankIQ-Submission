"""Check saved artifacts using inference only."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from run_experiments import metrics

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "reports" / "experiments"


def main():
    path = ROOT / "data" / "raw" / "bank-full.csv"
    audit = json.loads((RESULTS / "dataset.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == audit["sha256"]
    df = pd.read_csv(path, sep=";")
    assert df.shape == (45211, 17)
    X, y = df.drop(columns=["duration", "y"]), df.y.eq("yes").astype(int)
    dev, holdout = train_test_split(X.index, test_size=.2, random_state=42, stratify=y)
    np.testing.assert_array_equal(holdout, pd.read_csv(RESULTS / "holdout_indices.csv").row_index)
    assert not set(dev).intersection(holdout)
    assert len(dev) + len(holdout) == len(df)
    assert abs(y.loc[dev].mean() - y.loc[holdout].mean()) < .001
    observed = df[["pdays", "previous", "poutcome"]]
    absent = observed.previous.eq(0)
    assert observed.loc[absent, "pdays"].eq(-1).all()
    assert observed.loc[absent, "poutcome"].eq("unknown").all()
    assert observed.loc[~absent, "pdays"].ge(0).all()

    bundle = joblib.load(ROOT / "models" / "bank_marketing_v1.joblib")
    metadata = bundle["metadata"]
    assert metadata == json.loads((RESULTS / "frozen_configuration.json").read_text())
    assert X.shape[1] == 15 and list(X) == metadata["features"]
    assert metadata["selected"] == "Random Forest" and metadata["thresholds"]["Random Forest"] == .24
    saved = pd.read_csv(RESULTS / "holdout.csv").set_index("Model")
    assert set(bundle["models"]) == set(saved.index) - {"Baseline"}
    assert y.loc[dev].mean() < .5
    for name, threshold in metadata["thresholds"].items():
        assert threshold == saved.at[name, "Threshold"]
        if name == "Baseline":
            scores = np.zeros(len(holdout))
        else:
            model = bundle["models"][name]
            assert list(model.feature_names_in_) == list(X) and list(model.classes_) == [0, 1]
            prep = model["preprocessor"]
            assert prep.named_transformers_["num"]["impute"].strategy == "median"
            assert prep.named_transformers_["cat"]["encode"].handle_unknown == "ignore"
            scores = model.predict_proba(X.loc[holdout])[:, 1]
        calculated = metrics(y.loc[holdout], scores, threshold)
        np.testing.assert_allclose(list(calculated.values()), saved.loc[name, list(calculated)], atol=1e-12)
        print(f"{name}: all saved holdout metrics match")

    grid = pd.read_csv(RESULTS / "grid_search.csv")
    assert set(grid.Model) == set(saved.index)
    assert all(f"split{fold}_test_score" in grid for fold in range(3))
    assert all("mean_train_score" in grid and len(grid[grid.Model == name]) > 1
               for name in ["KNN", "Decision Tree"])
    assert len(pd.read_csv(RESULTS / "controlled.csv")) == 3
    thresholds = pd.read_csv(RESULTS / "thresholds.csv")
    assert thresholds.groupby("Model").size().eq(100).all()
    robustness = pd.read_csv(RESULTS / "robustness.csv")
    assert set(robustness.Scenario) == {"Clean", "Missing 10%", "Age/balance noise", "Cellular group shift"}
    scratch = json.loads((RESULTS / "scratch.json").read_text())
    assert scratch["agreement"] == 1 and scratch["validation"] == 400
    print("Dataset, stratified split, pipeline schema and existing experiment artifacts verified.")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
