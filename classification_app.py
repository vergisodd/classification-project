"""
BDA700 Health Analytics, Project Milestone 2
Part B: Streamlit classification app

Group: Harleen Kaur, Mahdi Rasoulitilehnoei

Loads the trained model (classification_model.joblib), lets the user enter a
patient's 13 clinical values and returns a heart disease prediction with its
probability and an explanation of what drove it.

Run locally:  streamlit run classification_app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).parent
MODEL_PATH = HERE / "classification_model.joblib"
METRICS_PATH = HERE / "model_metrics.json"
DATA_PATH = HERE / "heart_cleveland.csv"

st.set_page_config(page_title="Heart Disease Risk Classifier", page_icon="🫀", layout="wide")

RED = "#d7263d"
GREEN = "#1e8e4f"
GRAY = "#a8a8a8"
GRAY_DARK = "#6b6b6b"
TEXT = "#31333f"
TEXT_SOFT = "#6b6b6b"

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]

# Every input: label shown to the user, help text, and either a numeric range
# or a set of choices that map readable labels to the dataset's codes.
INPUTS = {
    "age": dict(label="Age (years)", kind="int", min=18, max=100, step=1,
                help="Patient age in years. The training data covers ages 29 to 77."),
    "sex": dict(label="Sex", kind="choice", choices={"Female": 0, "Male": 1},
                help="Biological sex as recorded in the dataset."),
    "cp": dict(label="Chest pain type", kind="choice",
               choices={"Typical angina": 1, "Atypical angina": 2,
                        "Non-anginal pain": 3, "No chest pain (asymptomatic)": 4},
               help="Type of chest pain the patient reported."),
    "trestbps": dict(label="Resting blood pressure (mm Hg)", kind="int", min=80, max=220, step=1,
                     help="Systolic blood pressure at rest, on admission to hospital."),
    "chol": dict(label="Serum cholesterol (mg/dl)", kind="int", min=100, max=600, step=1,
                 help="Total serum cholesterol."),
    "fbs": dict(label="Fasting blood sugar above 120 mg/dl", kind="choice", choices={"No": 0, "Yes": 1},
                help="Whether fasting blood sugar was above 120 mg/dl."),
    "restecg": dict(label="Resting ECG result", kind="choice",
                    choices={"Normal": 0, "ST-T wave abnormality": 1, "Left ventricular hypertrophy": 2},
                    help="Result of the electrocardiogram taken at rest."),
    "thalach": dict(label="Maximum heart rate reached (bpm)", kind="int", min=60, max=220, step=1,
                    help="Highest heart rate reached during the exercise stress test."),
    "exang": dict(label="Chest pain brought on by exercise", kind="choice", choices={"No": 0, "Yes": 1},
                  help="Whether the exercise test caused angina (exercise-induced angina)."),
    "oldpeak": dict(label="ST depression during exercise (mm)", kind="float", min=0.0, max=7.0, step=0.1,
                    help="How far the ST segment dropped during exercise compared with rest (oldpeak)."),
    "slope": dict(label="Slope of the peak exercise ST segment", kind="choice",
                  choices={"Upsloping": 1, "Flat": 2, "Downsloping": 3},
                  help="Shape of the ST segment at peak exercise."),
    "ca": dict(label="Major vessels coloured by fluoroscopy", kind="choice",
               choices={"0": 0, "1": 1, "2": 2, "3": 3},
               help="Number of major blood vessels (0 to 3) seen on fluoroscopy."),
    "thal": dict(label="Thallium stress test result", kind="choice",
                 choices={"Normal": 3, "Fixed defect": 6, "Reversible defect": 7},
                 help="Result of the thallium heart scan."),
}
SHORT = {
    "age": "Age", "sex": "Sex", "cp": "Chest pain type", "trestbps": "Resting blood pressure",
    "chol": "Cholesterol", "fbs": "Fasting blood sugar", "restecg": "Resting ECG",
    "thalach": "Maximum heart rate", "exang": "Exercise-induced chest pain",
    "oldpeak": "ST depression", "slope": "ST slope", "ca": "Vessels on fluoroscopy",
    "thal": "Thallium test",
}
UNITS = {"age": " years", "trestbps": " mm Hg", "chol": " mg/dl", "thalach": " bpm", "oldpeak": " mm"}
SECTIONS = [
    ("Patient", ["age", "sex"]),
    ("Symptoms and resting tests", ["cp", "trestbps", "chol", "fbs", "restecg"]),
    ("Exercise stress test", ["thalach", "exang", "oldpeak", "slope"]),
    ("Imaging", ["ca", "thal"]),
]

st.markdown(
    """
    <style>
      .block-container {padding-top: 3.5rem; max-width: 1200px;}
      .lead {font-size: 1.1rem; color: #4a4a4a; line-height: 1.55;}
      .result-card {border-radius: 12px; padding: 1.1rem 1.3rem; margin-bottom: .6rem;
                    border: 1px solid #e6e6e6; border-left-width: 8px; background: #ffffff;}
      .result-label {font-size: .85rem; text-transform: uppercase; letter-spacing: .06em;
                     color: #6b6b6b; font-weight: 600;}
      .result-main {font-size: 1.7rem; font-weight: 700; color: #31333f; margin: .2rem 0;}
      .result-sub {font-size: 1rem; color: #4a4a4a;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    path = DATA_PATH if DATA_PATH.exists() else HERE / "data" / "heart_cleveland.csv"
    return pd.read_csv(path)


@st.cache_data
def load_metrics() -> dict:
    with open(METRICS_PATH) as f:
        return json.load(f)


@st.cache_resource
def load_model():
    """Load the saved pipeline. If the file was made with a different library
    version and cannot be read, rebuild it the same way as train_model.py."""
    try:
        return joblib.load(MODEL_PATH), True
    except Exception:
        from sklearn.model_selection import train_test_split  # noqa: local import for the fallback only
        import train_model

        metrics = load_metrics()
        df = load_data()
        X_train, _, y_train, _ = train_test_split(
            df[FEATURES], df["heart_disease"], test_size=0.2,
            stratify=df["heart_disease"], random_state=metrics["random_state"],
        )
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline

        model = Pipeline([
            ("preprocess", train_model.build_preprocessor()),
            ("model", LogisticRegression(max_iter=5000, **metrics["best_params"])),
        ]).fit(X_train, y_train)
        return model, False


df = load_data()
metrics = load_metrics()
model, loaded_from_file = load_model()
train_df = df.drop(index=metrics["test_index"])
test_df = df.loc[metrics["test_index"]]


@st.cache_data
def explainer_baseline(_model, train: pd.DataFrame) -> np.ndarray:
    """Average transformed training patient, used as the reference point."""
    return np.asarray(_model.named_steps["preprocess"].transform(train[FEATURES])).mean(axis=0)


baseline = explainer_baseline(model, train_df)


@st.cache_data
def single_feature_auc() -> float:
    """Cross-validated AUC of maximum heart rate alone, on the same training patients."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=metrics["random_state"])
    pipe = make_pipeline(StandardScaler(), LogisticRegression())
    return float(cross_val_score(pipe, train_df[["thalach"]], train_df["heart_disease"],
                                 cv=cv, scoring="roc_auc").mean())


def explain(row: pd.DataFrame) -> pd.Series:
    """Contribution of each input to the log-odds, compared with an average patient.
    Exact for logistic regression: coefficient x (value minus average)."""
    pre = model.named_steps["preprocess"]
    coef = model.named_steps["model"].coef_[0]
    z = np.asarray(pre.transform(row[FEATURES]))[0]
    contrib = coef * (z - baseline)
    names = pre.get_feature_names_out()
    owner = []
    for n in names:
        block, col = n.split("__", 1)
        owner.append(col.rsplit("_", 1)[0] if block == "categorical" else col)
    return pd.Series(contrib, index=owner).groupby(level=0).sum()


def readable(feature: str, value) -> str:
    spec = INPUTS[feature]
    if spec["kind"] == "choice":
        label = {v: k for k, v in spec["choices"].items()}[int(value)]
        return f"{SHORT[feature]}: {label}"
    fmt = f"{value:.1f}" if spec["kind"] == "float" else f"{int(value)}"
    return f"{SHORT[feature]}: {fmt}{UNITS.get(feature, '')}"


# ---------------------------------------------------------------------------
# Presets for the input form
# ---------------------------------------------------------------------------
def typical_values() -> dict:
    vals = {}
    for f in FEATURES:
        if INPUTS[f]["kind"] == "choice":
            vals[f] = int(train_df[f].mode().iloc[0])
        elif INPUTS[f]["kind"] == "float":
            vals[f] = float(round(train_df[f].median(), 1))
        else:
            vals[f] = int(train_df[f].median())
    return vals


@st.cache_data
def example_patients() -> dict:
    """Two real patients from the held-out test set: one clear negative, one clear positive."""
    t = test_df.dropna(subset=FEATURES).copy()
    t["p"] = model.predict_proba(t[FEATURES])[:, 1]
    negatives = t[(t["heart_disease"] == 0) & (t["p"] < 0.5)]
    positives = t[(t["heart_disease"] == 1) & (t["p"] >= 0.5)]
    neg = negatives.loc[(negatives["p"] - 0.12).abs().idxmin()]
    pos = positives.loc[(positives["p"] - 0.88).abs().idxmin()]
    clean = lambda r: {f: (float(r[f]) if INPUTS[f]["kind"] == "float" else int(r[f])) for f in FEATURES}
    return {"neg": clean(neg), "pos": clean(pos)}


PRESETS = {
    "Typical values (most common answer or median for each field)": "typical",
    "Example: test-set patient without heart disease": "neg",
    "Example: test-set patient with heart disease": "pos",
}


def apply_preset() -> None:
    choice = PRESETS[st.session_state["preset"]]
    vals = typical_values() if choice == "typical" else example_patients()[choice]
    for f, v in vals.items():
        spec = INPUTS[f]
        st.session_state[f"in_{f}"] = (
            {c: k for k, c in spec["choices"].items()}[v] if spec["kind"] == "choice" else v
        )
    st.session_state.pop("result", None)


if "in_age" not in st.session_state:
    st.session_state["preset"] = list(PRESETS)[0]
    apply_preset()


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------
def style(fig: go.Figure, title: str | None = None, subtitle: str | None = None,
          height: int = 380, legend: bool = False) -> go.Figure:
    text, top = None, 20
    if title:
        text, top = f"<b>{title}</b>", 50
        if subtitle:
            text += f"<br><span style='font-size:13px;color:{TEXT_SOFT}'>{subtitle}</span>"
            top = 74
    fig.update_layout(
        template="plotly_white", height=height, showlegend=legend,
        title=dict(text=text, x=0, xref="container", xanchor="left", y=1, yref="container",
                   yanchor="top", pad=dict(t=12, l=6), font=dict(size=16)) if text else None,
        font=dict(family="Source Sans Pro, Helvetica, Arial, sans-serif", size=13, color=TEXT),
        margin=dict(l=10, r=20, t=top + (26 if legend else 0), b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, title_text=""),
        hoverlabel=dict(bgcolor="white"), plot_bgcolor="white", paper_bgcolor="white",
    )
    fig.update_xaxes(showgrid=False, zeroline=False, showline=True, linecolor="#cfcfcf")
    fig.update_yaxes(showgrid=True, gridcolor="#eeeeee", zeroline=False)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, theme=None, config={"displaylogo": False})


def probability_bar(p: float) -> go.Figure:
    color = RED if p >= metrics["threshold"] else GREEN
    fig = go.Figure()
    fig.add_shape(type="rect", x0=0, x1=1, y0=0.25, y1=0.75, fillcolor="#f0f0f0", line=dict(width=0))
    fig.add_shape(type="rect", x0=0, x1=p, y0=0.25, y1=0.75, fillcolor=color, line=dict(width=0))
    fig.add_shape(type="line", x0=metrics["threshold"], x1=metrics["threshold"], y0=0.1, y1=0.9,
                  line=dict(color=TEXT, width=2))
    fig.add_annotation(x=metrics["threshold"], y=0.95, text="Decision threshold 50%", showarrow=False,
                       yanchor="bottom", font=dict(size=11, color=TEXT_SOFT))
    fig.update_xaxes(range=[0, 1], tickformat=".0%", tickvals=[0, 0.25, 0.5, 0.75, 1], showline=False)
    fig.update_yaxes(visible=False, range=[0, 1.2])
    fig.update_layout(height=140, margin=dict(l=20, r=30, t=10, b=30), plot_bgcolor="white",
                      paper_bgcolor="white", font=dict(size=12, color=TEXT), showlegend=False)
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
tm = metrics["test_metrics"]
with st.sidebar:
    st.markdown("### 🫀 Heart Disease Risk Classifier")
    st.caption("BDA700 Health Analytics · Project Milestone 2")
    st.markdown(
        "**How to use**\n"
        "1. Pick a starting point, or keep the typical values.\n"
        "2. Enter the patient's values in the form.\n"
        "3. Press **Predict** to see the result and what drove it."
    )
    st.divider()
    st.markdown("**Model**")
    st.caption(
        f"{metrics['chosen_model']} (C = {metrics['best_params'].get('C', 'n/a')}), trained on "
        f"{metrics['n_train']} patients and tested on {metrics['n_test']} patients it had not seen."
    )
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", f"{tm['accuracy']:.0%}")
    c2.metric("ROC AUC", f"{tm['roc_auc']:.2f}")
    c1.metric("Sensitivity", f"{tm['recall']:.0%}")
    c2.metric("Specificity", f"{tm['specificity']:.0%}")
    if not loaded_from_file:
        st.caption("Note: the saved model file could not be read with this library version, "
                   "so the same model was rebuilt from the training data on startup.")
    st.divider()
    st.caption("**Data:** UCI Heart Disease, Cleveland cohort (303 patients)")
    st.caption("**Group:** Harleen Kaur, Mahdi Rasoulitilehnoei")
    st.caption("For learning purposes only. Not a medical device and not medical advice.")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Heart Disease Risk Classifier")
st.markdown(
    "<p class='lead'>Enter a patient's clinical measurements and the model estimates the "
    "probability of heart disease (at least 50% narrowing of a major coronary artery on "
    "angiography). The model is a logistic regression trained on the UCI Cleveland "
    "heart disease data.</p>",
    unsafe_allow_html=True,
)

tab_predict, tab_perf, tab_data = st.tabs(["Predict", "Model performance", "About the data and model"])

# ---------------------------------------------------------------------------
# Tab 1: Predict
# ---------------------------------------------------------------------------
with tab_predict:
    st.selectbox(
        "Start from", list(PRESETS), key="preset", on_change=apply_preset,
        help="Fill the form with typical values or with a real patient from the test set, then edit any field.",
    )

    with st.form("patient_form"):
        for title, feats in SECTIONS:
            st.markdown(f"**{title}**")
            cols = st.columns(len(feats) if len(feats) < 4 else 4)
            for i, f in enumerate(feats):
                spec = INPUTS[f]
                col = cols[i % len(cols)]
                key = f"in_{f}"
                if spec["kind"] == "choice":
                    col.selectbox(spec["label"], list(spec["choices"]), key=key, help=spec["help"])
                elif spec["kind"] == "float":
                    col.number_input(spec["label"], min_value=spec["min"], max_value=spec["max"],
                                     step=spec["step"], format="%.1f", key=key, help=spec["help"])
                else:
                    col.number_input(spec["label"], min_value=spec["min"], max_value=spec["max"],
                                     step=spec["step"], key=key, help=spec["help"])
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        values = {}
        for f in FEATURES:
            raw = st.session_state[f"in_{f}"]
            values[f] = INPUTS[f]["choices"][raw] if INPUTS[f]["kind"] == "choice" else raw
        row = pd.DataFrame([values])[FEATURES]
        prob = float(model.predict_proba(row)[0, 1])
        st.session_state["result"] = {"values": values, "prob": prob}

    result = st.session_state.get("result")
    if result is None:
        st.info("Fill in the form and press **Predict** to see the model's estimate.")
    else:
        values, prob = result["values"], result["prob"]
        row = pd.DataFrame([values])[FEATURES]
        positive = prob >= metrics["threshold"]
        color = RED if positive else GREEN
        icon = "⚠️" if positive else "✅"
        headline = "Heart disease predicted" if positive else "No heart disease predicted"
        st.divider()
        left, right = st.columns([1, 1.25])
        with left:
            st.markdown(
                f"<div class='result-card' style='border-left-color:{color}'>"
                f"<div class='result-label'>Prediction</div>"
                f"<div class='result-main'>{icon} {headline}</div>"
                f"<div class='result-sub'>Estimated probability of heart disease: <b>{prob:.0%}</b></div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            show(probability_bar(prob))
            if 0.35 <= prob <= 0.65:
                st.warning("This estimate is close to the 50% threshold, so the prediction is uncertain.")
            out_of_range = [
                SHORT[f] for f in ["age", "trestbps", "chol", "thalach", "oldpeak"]
                if not (df[f].min() <= values[f] <= df[f].max())
            ]
            if out_of_range:
                st.warning(
                    "Outside the range seen in the training data: " + ", ".join(out_of_range)
                    + ". Predictions for these values are less reliable."
                )
            st.caption(
                f"How to read this: the model gives this patient an estimated {prob:.0%} probability of "
                "heart disease, based on patterns in 242 training patients. Estimates of 50% or more are "
                "classified as heart disease. It is a statistical estimate, not a diagnosis."
            )
        with right:
            contrib = explain(row)
            top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)[::-1]
            labels = [readable(f, values[f]) for f in top.index]
            fig = go.Figure(go.Bar(
                x=top.values, y=labels, orientation="h",
                marker=dict(color=[RED if v > 0 else GRAY for v in top.values], cornerradius=3),
                hovertemplate="%{y}<br>Effect on log-odds: %{x:+.2f}<extra></extra>",
            ))
            fig.add_vline(x=0, line=dict(color=TEXT, width=1))
            span = max(0.5, float(np.abs(top.values).max()) * 1.35)
            fig.update_xaxes(range=[-span, span], showticklabels=False)
            fig.add_annotation(x=-span, y=1.0, xref="x", yref="paper", text="◀ lowers",
                               showarrow=False, xanchor="left", yanchor="bottom", font=dict(size=12, color=TEXT_SOFT))
            fig.add_annotation(x=span, y=1.0, xref="x", yref="paper", text="raises ▶",
                               showarrow=False, xanchor="right", yanchor="bottom", font=dict(size=12, color=TEXT_SOFT))
            fig.update_yaxes(showgrid=False)
            style(fig, "What drove this prediction",
                  "Biggest effects compared with an average patient in the training data", height=400)
            fig.update_layout(margin=dict(t=100))
            show(fig)

        st.caption(
            "These effects show what the model learned from the data. They are associations, not causes: "
            "for example, a low maximum heart rate can also reflect medication or fitness, which the "
            "dataset does not record."
        )
        ups = [readable(f, values[f]) for f in contrib.sort_values(ascending=False).index if contrib[f] > 0.05][:3]
        downs = [readable(f, values[f]) for f in contrib.sort_values().index if contrib[f] < -0.05][:3]
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Raised the estimate most**")
            st.markdown("\n".join(f"- {u}" for u in ups) if ups else "- None of note")
        with c2:
            st.markdown("**Lowered the estimate most**")
            st.markdown("\n".join(f"- {d}" for d in downs) if downs else "- None of note")

        with st.expander("Values used for this prediction"):
            st.dataframe(
                pd.DataFrame({"Field": [INPUTS[f]["label"] for f in FEATURES],
                              "Value": [readable(f, values[f]).split(": ", 1)[1] for f in FEATURES]}),
                hide_index=True,
            )
        st.caption(
            "This tool is for learning purposes. It was trained on 1980s data from one clinic and cannot "
            "replace a clinical assessment."
        )

# ---------------------------------------------------------------------------
# Tab 2: Model performance
# ---------------------------------------------------------------------------
with tab_perf:
    st.subheader("How well does the model classify patients it has not seen?")
    st.markdown(
        f"The data was split into a training set ({metrics['n_train']} patients) and a held-out test set "
        f"({metrics['n_test']} patients) with the same share of heart disease in each. All model choices "
        "were made with 5-fold cross-validation on the training set; the test set was used once, at the end."
    )
    ci = metrics["test_ci"]
    m = st.columns(6)
    for col, (label, key, fmt, note) in zip(m, [
        ("Accuracy", "accuracy", "{:.1%}", "correct predictions"),
        ("ROC AUC", "roc_auc", "{:.3f}", "ranking quality, 1.0 = perfect"),
        ("Sensitivity (recall)", "recall", "{:.1%}", "heart disease cases caught"),
        ("Specificity", "specificity", "{:.1%}", "healthy patients cleared"),
        ("Precision", "precision", "{:.1%}", "positive calls that were right"),
        ("F1 score", "f1", "{:.3f}", "balance of precision and recall"),
    ]):
        col.metric(label, fmt.format(tm[key]))
        col.caption(note)
        col.caption(f"95% CI {fmt.format(ci[key][0])} to {fmt.format(ci[key][1])}")

    cm = metrics["confusion_matrix"]
    left, right = st.columns(2)
    with left:
        z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        text = [[f"<b>{cm['tn']}</b><br>correctly cleared", f"<b>{cm['fp']}</b><br>false alarms"],
                [f"<b>{cm['fn']}</b><br>missed cases", f"<b>{cm['tp']}</b><br>correctly caught"]]
        fig = go.Figure(go.Heatmap(
            z=z, x=["Predicted: no disease", "Predicted: disease"], y=["Actual: no disease", "Actual: disease"],
            text=text, texttemplate="%{text}", textfont=dict(size=14),
            colorscale=[[0, "#f7f7f7"], [1, "#9dc8f7"]], showscale=False, xgap=3, ygap=3,
            hovertemplate="%{y}, %{x}: %{z}<extra></extra>",
        ))
        fig.update_yaxes(autorange="reversed", showgrid=False)
        style(fig, "Confusion matrix", f"Test set, {metrics['n_test']} patients, threshold 50%", height=380)
        show(fig)
    with right:
        roc = metrics["roc_curve"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#cfcfcf", width=1.5),
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", line=dict(color=RED, width=2.5),
                                 fill="tozeroy", fillcolor="rgba(215,38,61,0.08)",
                                 hovertemplate="False positive rate %{x:.0%}<br>Sensitivity %{y:.0%}<extra></extra>"))
        fig.add_annotation(x=0.6, y=0.3, text=f"<b>AUC = {tm['roc_auc']:.3f}</b>", showarrow=False,
                           font=dict(size=14, color=TEXT))
        fig.update_xaxes(title_text="False positive rate", range=[0, 1], tickformat=".0%")
        fig.update_yaxes(title_text="Sensitivity", range=[0, 1.02], tickformat=".0%")
        style(fig, "ROC curve", "Test set: every possible threshold at once", height=380)
        show(fig)

    st.markdown(
        f"""
**Reading the results.** On the test set the model caught **{cm['tp']} of {cm['tp'] + cm['fn']}** patients
with heart disease and correctly cleared **{cm['tn']} of {cm['tn'] + cm['fp']}** without it. In a screening
setting a missed case is usually more costly than a false alarm, so sensitivity matters most here.

**How sure can we be?** The test set has only {metrics['n_test']} patients, so the 95% confidence intervals
under each number are wide (for example, AUC {ci['roc_auc'][0]:.3f} to {ci['roc_auc'][1]:.3f}). The
cross-validated AUC on the training set (**{metrics['cv_auc_tuned']:.3f}**) is lower than the test AUC and is
the more conservative estimate for new patients. The Brier score of **{metrics['brier_score']:.3f}** (0 is
perfect, always guessing 50% scores 0.25) shows the predicted probabilities are reasonably accurate, not just
the yes/no calls.
        """
    )

    st.subheader("Which algorithm, and why")
    comp = pd.DataFrame(metrics["cv_comparison"]).sort_values("roc_auc")
    fig = go.Figure()
    colors = [RED if mname == metrics["chosen_model"] else GRAY for mname in comp["model"]]
    for mname, auc, c in zip(comp["model"], comp["roc_auc"], colors):
        fig.add_shape(type="line", x0=0.5, x1=auc, y0=mname, y1=mname, line=dict(color=c, width=3))
    fig.add_trace(go.Scatter(
        x=comp["roc_auc"], y=comp["model"], mode="markers+text",
        marker=dict(size=13, color=colors, line=dict(width=2, color="white")),
        text=[f"{a:.3f}" for a in comp["roc_auc"]], textposition="middle right",
        hovertemplate="%{y}<br>CV AUC %{x:.3f}<extra></extra>",
    ))
    fig.update_xaxes(range=[0.5, 1.0], title_text="Mean ROC AUC, 5-fold cross-validation (training set)",
                     showgrid=True, gridcolor="#eeeeee")
    fig.update_yaxes(showgrid=False)
    style(fig, "Logistic regression scored highest of five candidates",
          "Mean ROC AUC across 5 cross-validation folds on the training set", height=360)
    show(fig)
    table = comp.sort_values("roc_auc", ascending=False)[["model", "roc_auc", "accuracy", "recall", "precision", "f1"]]
    table.columns = ["Model", "ROC AUC", "Accuracy", "Sensitivity", "Precision", "F1"]
    st.dataframe(table.round(3), hide_index=True)
    st.markdown(
        f"Logistic regression had the best cross-validated AUC and is also the easiest to explain: its "
        f"coefficients show how each input moves the estimate, which is what the **What drove this "
        f"prediction** chart uses. The regularization strength was tuned by cross-validation "
        f"(best C = {metrics['best_params'].get('C')})."
    )

# ---------------------------------------------------------------------------
# Tab 3: About the data and model
# ---------------------------------------------------------------------------
with tab_data:
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Dataset")
        n_yes = int(df["heart_disease"].sum())
        st.markdown(
            f"""
- **Source:** UCI Machine Learning Repository, Heart Disease dataset, Cleveland Clinic cohort
- **Patients:** {len(df)}, of whom {n_yes} ({n_yes / len(df):.0%}) had heart disease
- **Target:** `num` 0 = no heart disease; 1 to 4 grouped into heart disease (same as Milestone 1)
- **Inputs:** the 13 clinical variables shown in the form
            """
        )
        st.subheader("Preparation and pipeline")
        st.markdown(
            """
1. Question marks in the raw file are treated as missing (`ca`: 4 patients, `thal`: 2 patients).
2. Stratified 80/20 split into training and test sets.
3. Numeric inputs (age, blood pressure, cholesterol, max heart rate, ST depression, vessels):
   median imputation, then standardization.
4. Yes/no inputs (sex, fasting blood sugar, exercise angina): most frequent value imputation.
5. Categories (chest pain, resting ECG, ST slope, thallium): most frequent imputation, then one-hot encoding.
6. Logistic regression, saved with the preprocessing as one scikit-learn pipeline in
   `classification_model.joblib`, so the app applies exactly the same steps to new inputs.
            """
        )
    with right:
        pre = model.named_steps["preprocess"]
        coef = model.named_steps["model"].coef_[0]
        owner = [n.split("__", 1)[1].rsplit("_", 1)[0] if n.startswith("categorical__") else n.split("__", 1)[1]
                 for n in pre.get_feature_names_out()]
        z = np.asarray(pre.transform(train_df[FEATURES]))
        importance = (pd.DataFrame(np.abs((z - z.mean(axis=0)) * coef), columns=owner)
                      .T.groupby(level=0).sum().T.mean().sort_values())
        fig = go.Figure(go.Bar(
            x=importance.values, y=[SHORT[f] for f in importance.index], orientation="h",
            marker=dict(color=[RED if f == "thalach" else "#257de0" for f in importance.index], cornerradius=3),
            hovertemplate="%{y}: %{x:.2f}<extra></extra>",
        ))
        fig.update_xaxes(title_text="Average effect on the log-odds")
        fig.update_yaxes(showgrid=False)
        style(fig, "Which inputs matter most to the model",
              "Red: maximum heart rate, our Milestone 1 story variable",
              height=470)
        show(fig)

    st.subheader("Why the model uses all 13 inputs")
    single = single_feature_auc()
    st.markdown(
        f"In Milestone 1 we found that maximum heart rate on its own separates the two groups only "
        f"moderately, because the groups overlap. Used alone in the same kind of model it reaches a "
        f"cross-validated AUC of **{single:.2f}**. Combining all 13 clinical inputs raises this to "
        f"**{metrics['cv_auc_tuned']:.2f}**, so the model uses every input and lets the training data "
        f"decide how much weight each one gets."
    )

    st.subheader("Link to Milestone 1")
    hr = df.groupby("heart_disease")["thalach"].median()
    st.markdown(
        f"Milestone 1 found that patients with heart disease reached a lower maximum heart rate "
        f"(median {hr[1]:.0f} vs {hr[0]:.0f} bpm) but that the groups overlap, so heart rate alone cannot "
        f"classify patients. The model confirms this: maximum heart rate still lowers the estimate as it "
        f"rises, but chest pain type, the number of vessels on fluoroscopy, the thallium result and sex "
        f"carry more weight once all 13 inputs are combined."
    )
    st.subheader("Limitations")
    st.markdown(
        """
- Small dataset (303 patients) from a single clinic, collected in the 1980s from patients referred for angiography.
- About two thirds of the patients are men, so the model has less information about women.
- No information on medication, fitness or other conditions, which also affect these measurements.
- The model has not been validated on other hospitals or on today's patients, so it is for learning only.
        """
    )
