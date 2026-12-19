from pathlib import Path

import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest
from batch_prediction import export_results, read_customers

BASE_DIR = Path(__file__).resolve().parent.parent


def check_page(test):
    assert not test.exception, [error.message for error in test.exception]
    assert not test.error, [error.value for error in test.error]


def main():
    bundle = joblib.load(BASE_DIR / "models" / "bank_marketing_v1.joblib")
    metadata = bundle["metadata"]
    test = AppTest.from_file(str(BASE_DIR / "app" / "app.py"), default_timeout=60).run()
    check_page(test)
    assert any(metric.value == "45,211" for metric in test.metric)
    assert any("Total Customer Records" in metric.label for metric in test.metric)
    assert len(test.get("plotly_chart")) == 2
    assert any(item.value == "Subscription Rate by Job" for item in test.subheader)
    saved = pd.read_csv(BASE_DIR / "reports" / "experiments" / "holdout.csv")
    selected = saved.set_index("Model").loc[metadata["selected"]]
    metrics = {item.label: item.value for item in test.metric}
    for label in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]:
        assert metrics[label] == f"{selected[label]:.2%}"
    assert metrics["Threshold"] == f"{selected['Threshold']:.2f}"
    test.get("button_group")[0].set_value("Dark").run()
    check_page(test)
    test.button(key="nav_Charts").click().run()
    check_page(test)
    assert len(test.get("plotly_chart")) == 10
    assert test.get("button_group")[0].value == "Dark"
    test.button(key="nav_Model Performance").click().run()
    check_page(test)
    assert len(test.dataframe[0].value) == 6
    pd.testing.assert_frame_equal(test.dataframe[0].value, saved)
    assert len(test.get("plotly_chart")) == 2
    test.button(key="nav_Prediction Result").click().run()
    check_page(test)
    assert test.info

    test.button(key="nav_Customer Prediction").click().run()
    days = "Days Since Previous Contact"
    count = "Previous Contacts"
    outcome = "Previous Campaign Outcome"
    for pdays, previous, poutcome in [(0, 0, "unknown"), (-1, 0, "success"), (-1, 1, "unknown")]:
        next(widget for widget in test.number_input if widget.label == days).set_value(pdays)
        next(widget for widget in test.number_input if widget.label == count).set_value(previous)
        next(widget for widget in test.selectbox if widget.label == outcome).set_value(poutcome)
        test.form_submit_button[0].click().run()
        assert test.error and not test.exception
        assert "prediction" not in test.session_state
    # The source data includes recorded previous contacts with an unknown outcome.
    next(widget for widget in test.number_input if widget.label == days).set_value(1)
    next(widget for widget in test.selectbox if widget.label == "Scheduled Contact Month").set_value("feb")
    next(widget for widget in test.number_input if widget.label == "Scheduled Contact Day").set_value(30)
    test.form_submit_button[0].click().run()
    assert any("valid day" in error.value for error in test.error)
    assert "prediction" not in test.session_state
    next(widget for widget in test.number_input if widget.label == "Scheduled Contact Day").set_value(29)
    test.form_submit_button[0].click().run()
    check_page(test)
    assert test.session_state["prediction"]["customer"].iloc[0]["poutcome"] == "unknown"
    assert test.session_state["prediction"]["customer"].iloc[0]["day"] == 29
    test = AppTest.from_file(str(BASE_DIR / "app" / "app.py"), default_timeout=60).run()
    messages = set()

    for name, model in bundle["models"].items():
        test.button(key="nav_Customer Prediction").click().run()
        check_page(test)
        assert all("Duration" not in widget.label for widget in test.number_input)
        assert any(widget.label == "Scheduled Contact Day" for widget in test.number_input)
        assert any(widget.label == "Scheduled Contact Month" for widget in test.selectbox)
        test.selectbox[-1].set_value(name)
        test.form_submit_button[0].click().run()
        check_page(test)
        assert test.success
        result = test.session_state["prediction"]
        row = result["customer"]
        assert row.columns.tolist() == metadata["features"]
        assert row.shape == (1, 15)
        assert row.select_dtypes(include="number").shape[1] == 6
        score = model.predict_proba(row)[0, 1]
        assert abs(score * 100 - result["probability"]) < 1e-8
        assert result["prediction"] == int(score >= metadata["thresholds"][name])
        test.button(key="nav_Prediction Result").click().run()
        check_page(test)
        assert any(metric.value == name for metric in test.metric)
        message = "Recommended for contact prioritization" if result["prediction"] else "Not prioritized for contact"
        assert any(item.value == message for item in [*test.success, *test.warning])
        assert any(metric.label == "Uncalibrated Model Score" and "/ 100" in metric.value for metric in test.metric)
        messages.add(message)

        missing = row.copy()
        missing["balance"] = float("nan")
        missing["job"] = pd.Series([None], dtype="str")
        assert 0 <= model.predict_proba(missing)[0, 1] <= 1
        print("Verified form, result, schema, threshold and missing values:", name)
    assert len(messages) == 2
    print("Verified all five Streamlit pages, inconsistent inputs, and both recommendation branches.")
    check_optional_features(test, bundle, row)


def check_optional_features(test, bundle, row):
    metadata = bundle["metadata"]
    content = pd.concat([row, row.assign(age=42), row.assign(age="bad", job="invalid"),
                         row.assign(previous=2), row.assign(age=None)], ignore_index=True)
    content["duration"] = 180
    content["y"] = "yes"
    content["id"] = "=1+1"
    payload = content.to_csv(index=False).encode()
    for invalid in (b"", row.drop(columns="age").to_csv(index=False).encode(),
                    b'age,job\n"unterminated', b"x" * (1024 * 1024 + 1)):
        try:
            read_customers(invalid, metadata)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid CSV was accepted")
    assert b"'=2+2" in export_results(pd.DataFrame({"Text": ["=2+2"]}))

    test.button(key="nav_Customer Prediction").click().run()
    next(widget for widget in test.get("button_group")
         if widget.key == "prediction_workflow").set_value("Batch CSV").run()
    check_page(test)
    test.file_uploader[0].upload("synthetic.csv", payload, "text/csv").run()
    next(button for button in test.button if button.label == "Run batch prediction").click().run()
    check_page(test)
    _, name, scored, issues, total = test.session_state["batch_output"]
    assert name == metadata["selected"]
    assert total == 5 and len(scored) == 3 and len(issues) == 2
    assert scored["Uncalibrated Model Score"].is_monotonic_decreasing
    assert set(scored["CSV row"]) == {2, 3, 6}
    assert scored["Decision Threshold"].eq(.24).all()
    assert "duration" not in scored and "y" not in scored and "id" not in scored
    score = bundle["models"][name].predict_proba(row)[0, 1]
    assert abs(scored.set_index("CSV row").loc[2, "Uncalibrated Model Score"] - score) < 1e-12
    next(button for button in test.button if button.label == "Reset batch").click().run()
    assert "batch_output" not in test.session_state

    test.button(key="nav_Charts").click().run()
    assert test.select_slider(key="simulator_threshold").value == .24
    curve = pd.read_csv(BASE_DIR / "reports/experiments/thresholds.csv")
    curve = curve[curve.Model == name].set_index("Threshold")
    for t in (.10, .24, .55):
        test.select_slider(key="simulator_threshold").set_value(t).run()
        check_page(test)
        displayed = {metric.label: metric.value for metric in test.metric}
        for metric in ["Precision", "Recall", "F1-Score", "Cost per record"]:
            assert displayed[metric] == f"{curve.loc[t, metric]:.3f}"
    next(button for button in test.button if button.label == "Reset threshold").click().run()
    assert test.select_slider(key="simulator_threshold").value == .24
    assert joblib.load(BASE_DIR / "models/bank_marketing_v1.joblib")["metadata"]["thresholds"][name] == .24

    assert any("NumPy prediction: class 0" in item.value for item in test.markdown)
    assert test.dataframe[-1].value["Training point"].iloc[:2].tolist() == [1, 2]
    test.number_input(key="lab_x").set_value(3.0)
    test.number_input(key="lab_y").set_value(2.0)
    test.slider(key="lab_k").set_value(3).run()
    check_page(test)
    assert any("class 1** · Votes: class 0 = 0, class 1 = 3" in item.value for item in test.markdown)
    assert test.dataframe[-1].value.Distance.is_monotonic_increasing
    next(button for button in test.button if button.label == "Reset KNN lab").click().run()
    assert test.slider(key="lab_k").value == 2
    assert test.number_input(key="lab_x").value == 1.0
    assert test.number_input(key="lab_y").value == 0.0
    print("Verified batch upload and reset, development simulator and reset, and NumPy KNN lab and reset.")


if __name__ == "__main__":
    main()
