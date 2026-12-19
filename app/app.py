
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.batch_prediction import consistency_errors, export_results, predict_batch, read_customers
from src.knn_numpy import NumpyKNN

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="BankIQ | Marketing Decision Support",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PATHS & MODEL LOADING
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "bank-full.csv"
MODEL_PATH = BASE_DIR / "models" / "bank_marketing_v1.joblib"
RESULTS_DIR = BASE_DIR / "reports" / "experiments"

@st.cache_resource
def load_models():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, sep=";")

# ==========================================
# CUSTOM CSS
# ==========================================

def experiment(name):
    return pd.read_csv(RESULTS_DIR / f"{name}.csv")


def apply_appearance(dark):
    bg, card, ink, muted, line, accent, tint = (
        ("#18121A", "#302333", "#F9EFF6", "#DDCAD9", "#69445E", "#DF91BD", "#3B2336")
        if dark else
        ("#F8F4F7", "#FFFFFF", "#251B23", "#63535F", "#DFC9D8", "#791B50", "#F3E2EC")
    )
    styles = Path(__file__).with_name("bankiq.css").read_text(encoding="utf-8")
    st.html(f"""
    <style>
    body, .stApp {{
        color-scheme: {'dark' if dark else 'light'};
        --bq-bg: {bg}; --bq-card: {card}; --bq-text: {ink}; --bq-muted: {muted};
        --bq-line: {line}; --bq-accent: {accent}; --bq-tint: {tint};
        --background-color: {bg}; --secondary-background-color: {card};
        --text-color: {ink}; --border-color: {line};
    }}
    {styles}
    </style>
    """)
    return ("plotly_dark" if dark else "plotly_white"), accent


def show_chart(figure, **kwargs):
    # Keep Plotly's native controls visible, including when there is no hover.
    figure.update_layout(modebar={
        "bgcolor": "rgba(0,0,0,0)",
        "color": "#F3E2EC" if mode == "Dark" else "#59143C",
        "activecolor": accent,
    })
    st.plotly_chart(figure, config={"displayModeBar": True, "displaylogo": False}, **kwargs)


def navigate(page):
    st.session_state["navigation"] = page

# ==========================================
# LOAD DATA AND MODELS
# ==========================================

try:
    bundle = load_models()
    metadata = bundle["metadata"]
    df = load_data()
except Exception as e:
    st.error(f"Could not load project files: {e}")
    st.stop()

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.session_state.setdefault("navigation", "Dashboard")
page = st.session_state["navigation"]
pages = {
    "Dashboard": ":material/dashboard:",
    "Customer Prediction": ":material/person_search:",
    "Prediction Result": ":material/assignment_turned_in:",
    "Model Performance": ":material/monitoring:",
    "Charts": ":material/bar_chart:",
}
with st.sidebar:
    st.html('<div class="bq-brand"><span class="bq-logo" aria-hidden="true">🏦</span><strong>BankIQ</strong></div>')
    st.caption("Marketing Decision Support System")
    st.divider()
    with st.container(key="bq_nav"):
        for label, icon in pages.items():
            st.button(label, icon=icon, width="stretch", key=f"nav_{label}",
                      type="primary" if page == label else "secondary",
                      on_click=navigate, args=(label,))
    st.divider()
    with st.container(key="bq_mode"):
        mode = st.segmented_control("Appearance", ["Light", "Dark"], default="Light",
                                    format_func=lambda option: (
                                        ":material/light_mode: Light" if option == "Light"
                                        else ":material/dark_mode: Dark"
                                    ), key="appearance", selection_mode="single", required=True)
    st.caption("Bank Marketing · Customer Subscription Prediction")
chart_template, accent = apply_appearance(mode == "Dark")
chart_scale = ["#A63C79", accent] if mode == "Dark" else ["#F3E2EC", "#791B50"]

# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    with st.container(key="bq_hero"):
        intro, action = st.columns([2, 1], vertical_alignment="center")
        with intro:
            st.caption("🏦 BankIQ · MARKETING INTELLIGENCE")
            st.title("Campaign overview")
            st.caption("Historical subscriptions and model evaluation for scheduled outreach.")
        with action:
            st.button("New Customer Prediction", icon=":material/person_add:", width="stretch",
                      on_click=navigate, args=("Customer Prediction",))
    st.subheader("Historical campaign overview")

    total_customers = len(df)
    subscriptions = (df["y"] == "yes").sum()
    non_subscriptions = (df["y"] == "no").sum()
    subscription_rate = subscriptions / total_customers * 100

    with st.container(key="bq_stats"):
        columns = st.columns(4)
        stats = [
            (":material/groups: Total Customer Records", f"{total_customers:,}"),
            (":material/check_circle: Subscribed", f"{subscriptions:,}"),
            (":material/person_off: Not Subscribed", f"{non_subscriptions:,}"),
            (":material/percent: Subscription Rate", f"{subscription_rate:.2f}%"),
        ]
        for column, (label, value) in zip(columns, stats):
            column.metric(label, value)

    selected = metadata["selected"]
    saved = experiment("holdout").set_index("Model").loc[selected]
    development = experiment("development_operating_points").set_index("Model").loc[selected]
    with st.container(key="bq_model"):
        st.markdown(f"**Recommended model · {selected}**")
        labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "Threshold"]
        for row in (labels[:3], labels[3:]):
            for column, label in zip(st.columns(3), row):
                column.metric(label, f"{saved[label]:.2%}" if label != "Threshold" else f"{saved[label]:.2f}")
        st.write(f"Selected for the lowest estimated development cost among the classifiers "
                 f"({development['Cost per record']:.3f} units per record at an illustrative 1:3 error-cost ratio).")
    st.caption("Campaign totals summarize the source dataset. Model metrics describe the historical holdout.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Subscription Distribution")

        fig = px.pie(
            df,
            names="y",
            hole=0.55,
            color="y",
            color_discrete_map={
                "yes": accent,
                "no": "#947f91"
            }
        )

        fig.update_layout(
            template=chart_template,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        show_chart(fig, width="stretch", theme=None)

    with col2:
        st.subheader("Subscription Rate by Job")

        job_counts = (
            df.groupby("job")["y"]
            .apply(lambda x: (x == "yes").mean() * 100)
            .sort_values(ascending=False)
            .reset_index(name="Subscription Rate")
        )

        fig = px.bar(
            job_counts,
            x="job",
            y="Subscription Rate",
            color="Subscription Rate",
            color_continuous_scale=chart_scale
        )

        fig.update_layout(
            template=chart_template,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        show_chart(fig, width="stretch", theme=None)

    st.subheader("Recent Customer Records")
    st.dataframe(df.head(10), width="stretch")

# ==========================================
# CUSTOMER PREDICTION
# ==========================================

elif page == "Customer Prediction":

    workflow = st.segmented_control("Prediction workflow", ["Single customer", "Batch CSV"],
                                    default="Single customer", required=True, key="prediction_workflow")
    if workflow == "Batch CSV":
        st.subheader("Batch Customer Prediction")
        st.caption("UTF-8 CSV, up to 1 MiB and 2,000 records. Extra columns, including duration and y, "
                   "are ignored. Blank values use the fitted imputers. Campaign consistency is "
                   "checked only where the relevant values are supplied. CSV rows are numbered "
                   "from 2, after the header. Uploads are processed in this session.")
        with st.expander("Allowed values and ranges"):
            for field, options in metadata["categories"].items():
                st.write(f"**{field}** · {', '.join(options)}")
            st.caption("Whole numbers only: age 18–100, day 1–31 subject to month, campaign ≥ 1, "
                       "pdays ≥ −1, previous ≥ 0. Negative balances are allowed. "
                       "With no previous contacts use −1 and unknown; with prior contacts use nonnegative days.")
        example = pd.DataFrame([
            dict(age=35, job="admin.", marital="married", education="secondary", default="no",
                 balance=1000, housing="no", loan="no", contact="cellular", day=15, month="jan",
                 campaign=2, pdays=-1, previous=0, poutcome="unknown"),
            dict(age=43, job="technician", marital="single", education="tertiary", default="no",
                 balance=550, housing="yes", loan="no", contact="cellular", day=29, month="feb",
                 campaign=1, pdays=15, previous=1, poutcome="success"),
        ], columns=metadata["features"])
        st.download_button("Download synthetic CSV template", export_results(example), "bankiq_template.csv", "text/csv")
        st.session_state.setdefault("batch_upload_version", 0)

        def reset_batch():
            st.session_state["batch_upload_version"] += 1
            st.session_state.pop("batch_output", None)
            st.session_state.pop("batch_model", None)

        st.button("Reset batch", on_click=reset_batch)
        upload = st.file_uploader("Upload customer CSV", type="csv", max_upload_size=1,
                                  key=f"batch_upload_{st.session_state['batch_upload_version']}")
        names = list(bundle["models"])
        name = st.selectbox("Batch model", names, index=names.index(metadata["selected"]), key="batch_model")
        if st.button("Run batch prediction", type="primary", disabled=upload is None):
            st.session_state.pop("batch_output", None)
            try:
                customers, issues, total = read_customers(upload.getvalue(), metadata)
                result = (predict_batch(customers, bundle["models"][name], metadata["thresholds"][name])
                          if not customers.empty else pd.DataFrame())
                st.session_state["batch_output"] = (upload.file_id, name, result, issues, total)
            except ValueError as exc:
                st.error(str(exc))
        output = st.session_state.get("batch_output")
        if output and upload is not None and output[:2] == (upload.file_id, name):
            _, _, result, issues, total = output
            prioritized = int(result["Recommendation"].eq("Prioritize contact").sum()) if len(result) else 0
            for column, (label, value) in zip(st.columns(5), [
                ("Total", total), ("Valid", len(result)), ("Invalid", len(issues)),
                ("Prioritized", prioritized), ("Not prioritized", len(result) - prioritized),
            ]):
                column.metric(label, value)
            if issues:
                st.warning("The rows below were not scored. Correct them in the CSV and upload it again.")
                st.dataframe(issues, hide_index=True)
            if len(result):
                st.caption("Scores are uncalibrated. The saved threshold determines contact priority.")
                st.dataframe(result, hide_index=True)
                st.download_button("Export scored records", export_results(result), "bankiq_scores.csv", "text/csv")
        elif output:
            st.session_state.pop("batch_output", None)
        st.stop()

    st.title("Customer Subscription Prediction")
    st.caption("Enter customer information to predict term deposit subscription.")
    st.caption("Enter the scheduled call details before the call begins.")

    with st.form("prediction_form"):

        st.subheader("Personal Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.number_input("Age", 18, 100, 35)

        with c2:
            job = st.selectbox(
                "Job",
                [
                    "admin.", "blue-collar", "entrepreneur",
                    "housemaid", "management", "retired",
                    "self-employed", "services", "student",
                    "technician", "unemployed", "unknown"
                ]
            )

        with c3:
            marital = st.selectbox(
                "Marital Status",
                ["married", "single", "divorced"]
            )

        c1, c2, c3 = st.columns(3)

        with c1:
            education = st.selectbox(
                "Education",
                ["primary", "secondary", "tertiary", "unknown"]
            )

        with c2:
            default = st.selectbox("Credit Default", ["no", "yes"])

        with c3:
            balance = st.number_input(
                "Account Balance",
                value=1000
            )

        st.divider()
        st.subheader("Financial Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            housing = st.selectbox("Housing Loan", ["no", "yes"])

        with c2:
            loan = st.selectbox("Personal Loan", ["no", "yes"])

        with c3:
            contact = st.selectbox(
                "Contact Type",
                ["cellular", "telephone", "unknown"]
            )

        st.divider()
        st.subheader("Current Campaign Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            day = st.number_input("Scheduled Contact Day", 1, 31, 15)

        with c2:
            month = st.selectbox(
                "Scheduled Contact Month",
                [
                    "jan", "feb", "mar", "apr", "may", "jun",
                    "jul", "aug", "sep", "oct", "nov", "dec"
                ]
            )

        c1, c2, c3 = st.columns(3)

        with c1:
            campaign = st.number_input(
                "Campaign Contacts (including scheduled call)",
                min_value=1,
                value=2
            )

        st.divider()
        st.subheader("Previous Campaign Information")
        c2, c3 = st.columns(2)
        with c2:
            pdays = st.number_input(
                "Days Since Previous Contact",
                min_value=-1,
                value=-1,
                help="Use -1 when there were no previous contacts."
            )

        with c3:
            previous = st.number_input(
                "Previous Contacts",
                min_value=0,
                value=0
            )

        poutcome = st.selectbox(
            "Previous Campaign Outcome",
            ["unknown", "failure", "other", "success"]
        )

        st.divider()
        st.subheader("Model Selection")
        st.caption(f"Recommended operating model: {metadata['selected']}")
        selected_model = st.selectbox(
            "Select Machine Learning Model",
            list(bundle["models"]),
            index=list(bundle["models"]).index(metadata["selected"])
        )

        submitted = st.form_submit_button(
            "Predict Subscription",
            width="stretch"
        )

    if submitted:

        errors = consistency_errors(day, month, pdays, previous, poutcome)
        if errors:
            st.error(errors[0])
            st.stop()

        customer = pd.DataFrame([{
            "age": age,
            "job": job,
            "marital": marital,
            "education": education,
            "default": default,
            "balance": balance,
            "housing": housing,
            "loan": loan,
            "contact": contact,
            "day": day,
            "month": month,
            "campaign": campaign,
            "pdays": pdays,
            "previous": previous,
            "poutcome": poutcome
        }], columns=metadata["features"])

        model = bundle["models"][selected_model]
        score = model.predict_proba(customer)[0, list(model.classes_).index(1)]
        threshold = metadata["thresholds"][selected_model]

        st.session_state["prediction"] = {
            "prediction": int(score >= threshold),
            "probability": score * 100,
            "threshold": threshold,
            "model": selected_model,
            "customer": customer
        }

        st.success("Prediction completed successfully!")
        st.info("Open Prediction Result from the sidebar to view the result.")

# ==========================================
# PREDICTION RESULT
# ==========================================

elif page == "Prediction Result":

    st.title("Contact Recommendation")

    st.button("New prediction", icon=":material/person_add:", on_click=navigate,
              args=("Customer Prediction",))

    if "prediction" not in st.session_state:

        st.info("No prediction available. Please use Customer Prediction first.")

    else:

        result = st.session_state["prediction"]

        prediction = result["prediction"]
        score = result["probability"]

        with st.container(key="bq_result"):
            if prediction == 1 or prediction == "yes":
                st.success("Recommended for contact prioritization", icon=":material/check_circle:")
            else:
                st.warning("Not prioritized for contact", icon=":material/info:")

        c1, c2, c3 = st.columns(3)
        c3.metric("Decision Threshold", f"{100 * result['threshold']:.0f} / 100")

        c1.metric(
            "Uncalibrated Model Score",
            f"{score:.2f} / 100"
        )

        c2.metric(
            "Selected Model",
            result["model"]
        )

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score,
            title={"text": "Uncalibrated Model Score"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": accent},
                "threshold": {"value": 100 * result["threshold"]}
            }
        ))

        fig.update_layout(
            template=chart_template,
            paper_bgcolor="rgba(0,0,0,0)"
        )

        show_chart(fig, width="stretch", theme=None)

        st.caption(f"Operating threshold: {100 * result['threshold']:.0f} / 100. "
                   "The score drives the contact recommendation and does not estimate "
                   "the customer's real-world chance of subscribing.")
        st.subheader("Customer Information")
        st.dataframe(result["customer"], width="stretch")

# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("Model Performance Comparison")

    performance = experiment("holdout")
    st.caption("Historical holdout at frozen operating thresholds. Positive class: yes.")
    st.caption(f"Recommended model: {metadata['selected']}. "
               "Operating thresholds were chosen on development data.")

    st.dataframe(
        performance.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-Score": "{:.2%}",
            "ROC-AUC": "{:.2%}",
            "Threshold": "{:.2f}",
            "Cost per record": "{:.3f}"
        }),
        width="stretch"
    )

    metric = st.selectbox(
        "Select Evaluation Metric",
        ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "Cost per record"]
    )

    fig = px.bar(
        performance.sort_values(metric, ascending=False),
        x="Model",
        y=metric,
        color=metric,
        color_continuous_scale=chart_scale,
        title=f"Model Comparison - {metric}"
    )

    fig.update_layout(
        template=chart_template,
        paper_bgcolor="rgba(0,0,0,0)"
    )

    show_chart(fig, width="stretch", theme=None)

    st.subheader("Development and holdout")
    st.caption("Random Forest minimized illustrative development cost (FP:FN 1:3). "
               "The holdout had historical exposure, and scores are uncalibrated.")
    st.dataframe(experiment("development_operating_points")[
        ["Model", "Threshold", "Precision", "Recall", "F1-Score", "Cost per record"]
    ], hide_index=True)
    names = performance["Model"].tolist()
    matrix_model = st.selectbox("Confusion matrix model", names, index=names.index(metadata["selected"]))
    counts = performance.set_index("Model").loc[matrix_model]
    matrix = px.imshow([[counts.TN, counts.FP], [counts.FN, counts.TP]],
                       x=["No", "Yes"], y=["No", "Yes"], text_auto=True,
                       labels={"x": "Predicted", "y": "Observed", "color": "Records"},
                       color_continuous_scale=chart_scale, template=chart_template)
    show_chart(matrix, theme=None, alt="Holdout counts by observed and predicted subscription.")
    st.image(str(RESULTS_DIR / "roc.png"), caption="Saved holdout ROC curves",
             alt="ROC curves compare five classifiers and the majority baseline.")

# ==========================================
# CHARTS
# ==========================================

elif page == "Charts":

    st.title("Data Analytics & Visualization")
    st.caption("Explore customer demographics and campaign performance.")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Subscription by Education")

        education_rate = (
            df.groupby("education")["y"]
            .apply(lambda x: (x == "yes").mean() * 100)
            .reset_index(name="Rate")
        )

        fig = px.bar(
            education_rate,
            x="education",
            y="Rate",
            color="Rate",
            color_continuous_scale=chart_scale
        )

        fig.update_layout(template=chart_template)
        show_chart(fig, width="stretch", theme=None)

    with col2:

        st.subheader("Subscription by Marital Status")

        marital_rate = (
            df.groupby("marital")["y"]
            .apply(lambda x: (x == "yes").mean() * 100)
            .reset_index(name="Rate")
        )

        fig = px.bar(
            marital_rate,
            x="marital",
            y="Rate",
            color="Rate",
            color_continuous_scale=chart_scale
        )

        fig.update_layout(template=chart_template)
        show_chart(fig, width="stretch", theme=None)

    st.subheader("Age Distribution")

    fig = px.histogram(
        df,
        x="age",
        color="y",
        nbins=30,
        barmode="overlay",
        opacity=0.7,
        color_discrete_map={
            "yes": accent,
            "no": "#947f91"
        }
    )

    fig.update_layout(template=chart_template)
    show_chart(fig, width="stretch", theme=None)

    st.subheader("Subscription by Month")

    month_rate = (
        df.groupby("month")["y"]
        .apply(lambda x: (x == "yes").mean() * 100)
        .reset_index(name="Rate")
    )

    fig = px.bar(
        month_rate,
        x="month",
        y="Rate",
        color="Rate",
        color_continuous_scale=chart_scale
    )

    fig.update_layout(template=chart_template)
    show_chart(fig, width="stretch", theme=None)

    st.subheader("Development experiments and robustness")
    controlled, complexity, threshold_tab, robustness, lab = st.tabs(
        ["Scaling and PCA", "Model complexity", "Threshold analysis", "Robustness", "KNN laboratory"]
    )
    with controlled:
        trials = experiment("controlled").rename(columns={"mean_test_score": "Validation F1"})
        fig = px.bar(trials, x="Model", y="Validation F1", color_discrete_sequence=[accent],
                     template=chart_template)
        show_chart(fig, theme=None, alt="Scaled full features achieved the highest validation F1.")
    with complexity:
        model_name = st.selectbox("Complexity experiment", ["Decision Tree", "KNN"])
        grid = experiment("grid_search")
        grid = grid[grid["Model"] == model_name].copy()
        if model_name == "Decision Tree":
            grid = grid[grid["param_classifier__min_samples_leaf"] == 1].copy()
            settings = [str(int(value)) if pd.notna(value) else "Unlimited"
                        for value in grid["param_classifier__max_depth"]]
        else:
            settings = grid["param_classifier__n_neighbors"].astype(int).astype(str)
        grid["Setting"] = settings
        grid = grid.rename(columns={"mean_train_score": "Training F1", "mean_test_score": "Validation F1"})
        show_chart(px.line(grid, x="Setting", y=["Training F1", "Validation F1"], markers=True,
                                template=chart_template, color_discrete_sequence=[accent, "#648d9e"]),
                        theme=None, alt="Training and validation F1 across model complexity settings.")
    with threshold_tab:
        st.subheader("Decision Threshold Simulator")
        selected = metadata["selected"]
        frozen = metadata["thresholds"][selected]
        thresholds = experiment("thresholds")
        thresholds = thresholds[thresholds["Model"] == selected].set_index("Threshold").sort_index()
        st.caption("Development out-of-fold results. Illustrative costs: FP = 1, FN = 3. "
                   "Lower thresholds can increase recall while increasing false positives.")

        def reset_threshold():
            st.session_state["simulator_threshold"] = frozen

        st.button("Reset threshold", on_click=reset_threshold)
        chosen = st.select_slider("Experimental threshold", options=thresholds.index.tolist(),
                                  value=frozen, format_func=lambda value: f"{value:.2f}",
                                  key="simulator_threshold")
        st.write(f"Frozen deployment threshold: **{frozen:.2f}** · Experimental difference: **{chosen-frozen:+.2f}**")
        measured = thresholds.loc[chosen]
        for column, label in zip(st.columns(4), ["Precision", "Recall", "F1-Score", "Cost per record"]):
            column.metric(label, f"{measured[label]:.3f}")
        st.dataframe(measured[["TP", "TN", "FP", "FN"]].astype(int).to_frame().T, hide_index=True)
        for labels, title in [
            (["Precision", "Recall", "F1-Score"], "Development classification metrics"),
            (["Cost per record"], "Illustrative development cost per record"),
        ]:
            fig = px.line(thresholds.reset_index(), x="Threshold", y=labels,
                          title=title, template=chart_template)
            fig.add_vline(x=frozen, line_dash="dash", line_color=accent, annotation_text="Frozen")
            if chosen != frozen:
                fig.add_vline(x=chosen, line_dash="dot", annotation_text="Experimental")
            show_chart(fig, theme=None, alt=title)
    with robustness:
        stress = experiment("robustness")
        show_chart(px.bar(stress, x="Scenario", y="Cost per record",
                                color_discrete_sequence=[accent], template=chart_template),
                        theme=None, alt="Illustrative cost increases in the three stress scenarios.")
        st.dataframe(stress[["Scenario", "Precision", "Recall", "F1-Score", "ROC-AUC", "Cost per record"]],
                     hide_index=True)

    with lab:
        st.subheader("NumPy KNN Laboratory")
        st.caption("Synthetic two-dimensional example. These controls do not affect the trained production model.")
        samples = np.array([[0, 0], [2, 0], [0, 2], [2, 2], [3, 2], [2, 3]])
        labels = np.array([0, 1, 0, 1, 1, 1])

        def reset_lab():
            st.session_state.update({"lab_x": 1.0, "lab_y": 0.0, "lab_k": 2})

        st.button("Reset KNN lab", on_click=reset_lab)
        x_col, y_col, k_col = st.columns(3)
        x = x_col.number_input("Sample x", -1.0, 4.0, 1.0, .25, key="lab_x")
        y = y_col.number_input("Sample y", -1.0, 4.0, 0.0, .25, key="lab_y")
        k = k_col.slider("Neighbors (K)", 1, len(samples), 2, key="lab_k")
        distances = np.sqrt(np.sum((samples - [x, y]) ** 2, axis=1))
        order = np.argsort(distances, kind="stable")
        neighbors = order[:k]
        votes = np.bincount(labels[neighbors], minlength=2)
        prediction = NumpyKNN(k=k).fit(samples, labels).predict([[x, y]])[0]
        st.write(f"**NumPy prediction: class {prediction}** · Votes: class 0 = {votes[0]}, class 1 = {votes[1]}")
        points = pd.DataFrame({"x": samples[:, 0], "y": samples[:, 1], "Class": labels.astype(str)})
        fig = px.scatter(points, x="x", y="y", color="Class", template=chart_template,
                         color_discrete_map={"0": "#528496", "1": accent})
        fig.update_traces(marker_size=12)
        fig.add_scatter(x=samples[neighbors, 0], y=samples[neighbors, 1], mode="markers",
                        name="Nearest neighbors", marker=dict(symbol="circle-open", size=20, color=accent))
        fig.add_scatter(x=[x], y=[y], mode="markers", name="New sample",
                        marker=dict(symbol="x", size=14, color="#C68725"))
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
        show_chart(fig, theme=None, alt="Synthetic class points, the new sample and its highlighted neighbors.")
        st.dataframe(pd.DataFrame({"Training point": order + 1, "Class": labels[order],
                                  "Distance": distances[order], "Neighbor": np.arange(len(order)) < k}),
                     hide_index=True)
        st.latex(r"d = \sqrt{(x-x_i)^2+(y-y_i)^2}")
        st.caption("Equal distances retain training row order. Equal vote counts favor the smaller class label. "
                   "At (1, 0) with K=2, points (0, 0) and (2, 0) both have distance 1. "
                   "They cast one vote each, so class 0 wins.")

# ==========================================
# FOOTER
# ==========================================

st.sidebar.divider()
st.sidebar.caption("University project · Powered by Python & Streamlit")
