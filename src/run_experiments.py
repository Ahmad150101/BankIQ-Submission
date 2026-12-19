import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from knn_numpy import NumpyKNN

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
OUT = BASE_DIR / "reports" / "experiments"
SEED = 42
NUM = ["age", "balance", "day", "campaign", "pdays", "previous"]


def save_json(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2), encoding="utf-8")


def pipeline(X, model, scale=True, reduction="passthrough"):
    categorical = [column for column in X if column not in NUM]
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler() if scale else "passthrough"),
    ])
    categories = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return Pipeline([
        ("preprocessor", ColumnTransformer([("num", numeric, NUM), ("cat", categories, categorical)])),
        ("reduction", reduction),
        ("classifier", model),
    ])


def metrics(y, score, threshold):
    pred = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0), "F1-Score": f1_score(y, pred),
        "ROC-AUC": roc_auc_score(y, score), "Brier": brier_score_loss(y, score),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "Cost per record": (fp + 3 * fn) / len(y),
    }


def search(name, estimator, grid, X, y, folds):
    fit = GridSearchCV(
        estimator, grid, cv=folds, scoring="f1", return_train_score=True,
        refit=False, error_score="raise", n_jobs=1,
    ).fit(X, y)
    table = pd.DataFrame(fit.cv_results_)
    table["Model"] = name
    print(name, fit.best_score_, fit.best_params_, flush=True)
    return fit, table


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = BASE_DIR / "data" / "raw" / "bank-full.csv"
    df = pd.read_csv(path, sep=";")
    X = df.drop(columns=["duration", "y"])
    y = df["y"].map({"no": 0, "yes": 1})
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=.2, random_state=SEED, stratify=y)
    folds = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(X_dev, y_dev))
    iqr_counts = {}
    for column in NUM + ["duration"]:
        values = df[column]
        if column == "pdays":
            values = values[values != -1]
        low, high = values.quantile([.25, .75])
        spread = high - low
        iqr_counts[column] = int(((values < low - 1.5 * spread) | (values > high + 1.5 * spread)).sum())
    save_json("dataset.json", {
        "shape": list(df.shape), "target_counts": df.y.value_counts().to_dict(),
        "missing": df.isna().sum().to_dict(), "unknown": (X == "unknown").sum().to_dict(),
        "duplicates": int(df.duplicated().sum()), "iqr_outlier_flags": iqr_counts,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    })
    pd.Series(X_test.index, name="row_index").to_csv(OUT / "holdout_indices.csv", index=False)

    # Shared folds for every classifier and controlled comparison.
    configurations = {
        "Baseline": (DummyClassifier(strategy="most_frequent"), {}, False),
        "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=SEED),
                                {"C": [.1, 1, 10], "class_weight": [None, "balanced"]}, True),
        "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
                          {"max_depth": [1, 3, 8, 16, None], "min_samples_leaf": [1, 10]}, False),
        "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=2),
                          {"n_estimators": [60, 100], "max_depth": [12, None],
                           "min_samples_leaf": [2, 8]}, False),
        "KNN": (KNeighborsClassifier(), {"n_neighbors": [1, 5, 15, 35, 75]}, True),
        "Naive Bayes": (GaussianNB(), {"var_smoothing": [1e-5, .001, .01, .1]}, True),
    }
    candidates, tables, cv_summary = {}, {}, []
    for name, (model, grid, scale) in configurations.items():
        estimator = pipeline(X_dev, model, scale)
        fit, tables[name] = search(name, estimator, {"classifier__" + k: v for k, v in grid.items()},
                                   X_dev, y_dev, folds)
        candidates[name] = estimator.set_params(**fit.best_params_)
        cv_summary.append({"Model": name, "Mean CV F1 at 0.5": fit.best_score_,
                           "Parameters": fit.best_params_})
    pd.concat(tables.values()).to_csv(OUT / "grid_search.csv", index=False)

    knn = KNeighborsClassifier(n_neighbors=15)
    controlled = []
    for name, estimator in [
        ("KNN unscaled", pipeline(X_dev, clone(knn), False)),
        ("KNN PCA 15", pipeline(X_dev, clone(knn), reduction=PCA(15, random_state=SEED))),
    ]:
        fit, table = search(name, estimator, {}, X_dev, y_dev, folds)
        row = table.iloc[0].to_dict()
        if name == "KNN PCA 15":
            row["fold_explained_variance"] = [
                float(clone(estimator).fit(X_dev.iloc[t], y_dev.iloc[t])
                      ["reduction"].explained_variance_ratio_.sum()) for t, _ in folds
            ]
        controlled.append(row)
    scaled = tables["KNN"].loc[tables["KNN"]["param_classifier__n_neighbors"] == 15].iloc[0].to_dict()
    scaled["Model"] = "KNN scaled all"
    controlled.append(scaled)
    pd.DataFrame(controlled).to_csv(OUT / "controlled.csv", index=False)
    pd.DataFrame(controlled).set_index("Model")["mean_test_score"].plot.bar(rot=15, ylabel="Mean CV F1 at 0.5")
    plt.tight_layout()
    plt.savefig(OUT / "controlled.png")
    plt.close()
    for name, parameter in [("Decision Tree", "max_depth"), ("KNN", "n_neighbors")]:
        table = tables[name]
        if name == "Decision Tree":
            table = table[table["param_classifier__min_samples_leaf"] == 1]
        labels = ["unlimited" if pd.isna(v) else str(v) for v in table["param_classifier__" + parameter]]
        plt.plot(labels, table.mean_train_score, "o-", label="Training")
        plt.plot(labels, table.mean_test_score, "o-", label="Validation")
        plt.xlabel(parameter)
        plt.ylabel("F1 at 0.5")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT / (name.replace(" ", "_") + "_complexity.png"))
        plt.close()

    train, val = folds[0]
    small_train, _ = train_test_split(train, train_size=2000, random_state=SEED, stratify=y_dev.iloc[train])
    small_val, _ = train_test_split(val, train_size=400, random_state=SEED, stratify=y_dev.iloc[val])
    prep = pipeline(X_dev, knn)["preprocessor"]
    a = prep.fit_transform(X_dev.iloc[small_train])
    b = prep.transform(X_dev.iloc[small_val])
    labels = y_dev.iloc[small_train].to_numpy()
    scratch = NumpyKNN(5).fit(a, labels).predict(b)
    library = KNeighborsClassifier(5, algorithm="brute").fit(a, labels).predict(b)
    manual = NumpyKNN(3).fit([[0], [2], [3], [10]], [0, 1, 1, 0]).predict([[2.5]])
    assert manual.tolist() == [1]
    save_json("scratch.json", {"training": len(a), "validation": len(b), "k": 5,
                              "agreement": float(np.mean(scratch == library)),
                              "disagreements": np.flatnonzero(scratch != library).tolist(),
                              "manual_prediction": manual.tolist()})

    # OOF operating points are development estimates after tuning on the same folds.
    thresholds, threshold_rows, calibration_rows = {}, [], []
    for name, estimator in candidates.items():
        scores = np.empty(len(X_dev))
        for train, val in folds:
            scores[val] = clone(estimator).fit(X_dev.iloc[train], y_dev.iloc[train]).predict_proba(X_dev.iloc[val])[:, 1]
        fraction, mean = calibration_curve(y_dev, scores, n_bins=10, strategy="quantile")
        calibration_rows.extend({"Model": name, "Mean score": x, "Observed positive fraction": z}
                                for x, z in zip(mean, fraction))
        rows = [{"Model": name, "Threshold": float(t), **metrics(y_dev, scores, t)}
                for t in np.arange(1, 101) / 100]
        threshold_rows.extend(rows)
        thresholds[name] = .5 if name == "Baseline" else min(
            rows, key=lambda row: (row["Cost per record"], -row["F1-Score"], -row["Threshold"])
        )["Threshold"]
    threshold_table = pd.DataFrame(threshold_rows)
    threshold_table.to_csv(OUT / "thresholds.csv", index=False)
    pd.DataFrame(calibration_rows).to_csv(OUT / "calibration.csv", index=False)
    operating = threshold_table[threshold_table.apply(lambda row: row.Threshold == thresholds[row.Model], axis=1)]
    operating.to_csv(OUT / "development_operating_points.csv", index=False)
    selected = operating[operating.Model != "Baseline"].sort_values(
        ["Cost per record", "F1-Score"], ascending=[True, False]).iloc[0].Model
    sensitivity = []
    for cost in [1, 3, 5]:
        for name, rows in threshold_table.groupby("Model"):
            best = rows.loc[(rows.FP + cost * rows.FN).idxmin()]
            sensitivity.append({"Model": name, "FN cost": cost, "Threshold": best.Threshold,
                                "Cost per record": (best.FP + cost * best.FN) / len(y_dev)})
    pd.DataFrame(sensitivity).to_csv(OUT / "cost_sensitivity.csv", index=False)
    selected_curve = threshold_table[threshold_table.Model == selected].set_index("Threshold")
    selected_curve[["Precision", "Recall", "F1-Score", "Cost per record"]].plot()
    plt.tight_layout()
    plt.savefig(OUT / "threshold.png")
    plt.close()
    metadata = {
        "version": "1", "selected": selected, "thresholds": thresholds, "features": X.columns.tolist(),
        "categories": {column: sorted(X_dev[column].dropna().unique()) for column in X if column not in NUM},
        "prediction_moment": "Immediately before the scheduled current call, counted in campaign",
        "seed": SEED, "development_size": len(X_dev), "holdout_size": len(X_test),
        "provenance": "Historical stratified 80/20 split, 3 development folds, FP:FN cost 1:3",
        "python": platform.python_version(),
        "dependencies": {p: version(p) for p in ["scikit-learn", "numpy", "scipy", "pandas", "joblib", "imbalanced-learn"]},
        "cv": cv_summary,
    }
    save_json("frozen_configuration.json", metadata)
    print("Frozen selection:", selected, thresholds[selected], flush=True)

    # Final holdout scoring starts only after the configuration has been saved.
    fitted, final = {}, []
    fig, roc_ax = plt.subplots()
    cm_fig, cm_axes = plt.subplots(2, 3, figsize=(10, 7))
    for (name, estimator), cm_ax in zip(candidates.items(), cm_axes.flat):
        start = perf_counter()
        fitted[name] = estimator.fit(X_dev, y_dev)
        elapsed = perf_counter() - start
        score = estimator.predict_proba(X_test)[:, 1]
        final.append({"Model": name, "Threshold": thresholds[name], "Fit seconds": elapsed,
                      **metrics(y_test, score, thresholds[name])})
        RocCurveDisplay.from_predictions(y_test, score, name=name, ax=roc_ax)
        ConfusionMatrixDisplay.from_predictions(y_test, score >= thresholds[name],
                                                ax=cm_ax, colorbar=False, labels=[0, 1])
        cm_ax.set_title(name)
    fig.tight_layout()
    fig.savefig(OUT / "roc.png")
    cm_fig.tight_layout()
    cm_fig.savefig(OUT / "confusion_matrices.png")
    plt.close("all")
    pd.DataFrame(final).to_csv(OUT / "holdout.csv", index=False)

    rng = np.random.default_rng(SEED)
    missing = X_test.mask(rng.random(X_test.shape) < .10)
    noisy = X_test.copy()
    for column in ["age", "balance"]:
        noisy[column] = noisy[column] + rng.normal(0, .1 * X_dev[column].std(), len(noisy))
    # Double the representation of cellular contacts by resampling the group mixture.
    weights = np.where(X_test.contact == "cellular", 2, 1).astype(float)
    shifted = X_test.iloc[rng.choice(len(X_test), len(X_test), replace=True, p=weights / weights.sum())]
    robustness = []
    for scenario, sample in [("Clean", X_test), ("Missing 10%", missing),
                             ("Age/balance noise", noisy), ("Cellular group shift", shifted)]:
        score = fitted[selected].predict_proba(sample)[:, 1]
        robustness.append({"Scenario": scenario, "Positive rate": y_test.loc[sample.index].mean(),
                           "Cellular share": (sample.contact == "cellular").mean(),
                           **metrics(y_test.loc[sample.index], score, thresholds[selected])})
    pd.DataFrame(robustness).to_csv(OUT / "robustness.csv", index=False)
    artifact = BASE_DIR / "models" / "bank_marketing_v1.joblib"
    deployed = {name: model for name, model in fitted.items() if name != "Baseline"}
    joblib.dump({"metadata": metadata, "models": deployed}, artifact, compress=3)
    for name, model in joblib.load(artifact)["models"].items():
        assert list(model.feature_names_in_) == metadata["features"]
        np.testing.assert_allclose(model.predict_proba(missing.iloc[:10]),
                                   deployed[name].predict_proba(missing.iloc[:10]))
    print(pd.DataFrame(final).to_string(index=False), flush=True)
    print("Verified reloaded artifacts:", artifact, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
