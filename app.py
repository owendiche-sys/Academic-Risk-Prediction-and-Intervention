from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st


# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Smart Academic Planning with Machine Learning",
    page_icon="🎓",
    layout="wide"
)


# =========================================================
# PATHS
# =========================================================
ROOT_DIR = Path.cwd()

PROCESSED_DIR = ROOT_DIR / "processed_data"
MODELS_DIR = ROOT_DIR / "model_artifacts"
APP_DIR = ROOT_DIR / "app_assets"


# =========================================================
# HELPERS
# =========================================================
def locate_metadata_file() -> Path:
    """
    Prefer the early-intervention model if it exists.
    """
    early_path = MODELS_DIR / "best_model_early_metadata.json"
    full_path = MODELS_DIR / "best_model_full_metadata.json"

    if early_path.exists():
        return early_path
    if full_path.exists():
        return full_path

    raise FileNotFoundError(
        "No saved model metadata file found. "
        "Run Notebook 3 first to create the model artifacts."
    )


@st.cache_resource
def load_model_bundle():
    """
    Load metadata, pipeline, and a reference dataset.
    """
    metadata_path = locate_metadata_file()

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    data_version = metadata["data_version"]
    model_path = MODELS_DIR / f"best_model_{data_version}.joblib"
    feature_schema_path = APP_DIR / f"feature_schema_{data_version}.csv"

    if data_version == "early":
        data_path = PROCESSED_DIR / "student_outcomes_early_intervention.csv"
    else:
        data_path = PROCESSED_DIR / "student_outcomes_clean.csv"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. Run Notebook 3 first."
        )

    if not data_path.exists():
        raise FileNotFoundError(
            f"Processed data file not found: {data_path}. Run Notebook 1 first."
        )

    pipeline = joblib.load(model_path)
    reference_df = pd.read_csv(data_path)

    if feature_schema_path.exists():
        feature_schema_df = pd.read_csv(feature_schema_path)
    else:
        feature_columns = metadata["feature_columns"]
        feature_schema_df = pd.DataFrame({
            "feature_name": feature_columns,
            "dtype_in_reference_data": [
                str(reference_df[col].dtype) for col in feature_columns
            ],
            "sample_value": [
                reference_df[col].iloc[0] for col in feature_columns
            ]
        })

    return metadata, pipeline, reference_df, feature_schema_df


def get_value(row: pd.Series, column: str, default=np.nan):
    """
    Safe column lookup for optional fields.
    """
    return row[column] if column in row.index else default


def map_risk_level(predicted_target: str, confidence: float) -> str:
    """
    Convert model output into an academic planning risk level.
    """
    if predicted_target == "Dropout":
        return "High Risk"
    if predicted_target == "Enrolled":
        return "Medium Risk"
    if predicted_target == "Graduate":
        if pd.notna(confidence) and confidence < 0.55:
            return "Medium Risk"
        return "Low Risk"
    return "Review Needed"


def generate_recommendations(row: pd.Series) -> list:
    """
    Rule-based academic planning recommendations.
    """
    recommendations = []

    risk_level = row["risk_level"]

    tuition_up_to_date = get_value(row, "tuition_fees_up_to_date")
    debtor = get_value(row, "debtor")
    scholarship_holder = get_value(row, "scholarship_holder")
    first_sem_approved = get_value(row, "curricular_units_1st_sem_approved")
    first_sem_grade = get_value(row, "curricular_units_1st_sem_grade")
    first_sem_enrolled = get_value(row, "curricular_units_1st_sem_enrolled")
    admission_grade = get_value(row, "admission_grade")
    previous_grade = get_value(row, "previous_qualification_grade")
    displaced = get_value(row, "displaced")
    age_at_enrollment = get_value(row, "age_at_enrollment")

    if risk_level == "High Risk":
        recommendations.append("Prioritise immediate academic advisor outreach.")
        recommendations.append("Create a short-term intervention plan with weekly monitoring.")
    elif risk_level == "Medium Risk":
        recommendations.append("Schedule a check-in with academic support within the next two weeks.")
        recommendations.append("Monitor progress through milestone-based study planning.")
    elif risk_level == "Low Risk":
        recommendations.append("Maintain current study plan and continue periodic progress review.")

    if pd.notna(tuition_up_to_date) and tuition_up_to_date == 0:
        recommendations.append("Refer student to financial support services regarding tuition status.")
    if pd.notna(debtor) and debtor == 1:
        recommendations.append("Flag for financial risk review and payment support guidance.")
    if pd.notna(scholarship_holder) and scholarship_holder == 0 and risk_level != "Low Risk":
        recommendations.append("Review eligibility for bursary, hardship, or scholarship support.")
    if pd.notna(first_sem_approved) and first_sem_approved <= 3:
        recommendations.append("Recommend tutoring or extra support in core first-semester modules.")
    if pd.notna(first_sem_grade) and first_sem_grade < 11:
        recommendations.append("Develop a targeted revision plan focused on weak academic areas.")
    if pd.notna(first_sem_enrolled) and first_sem_enrolled >= 8 and risk_level != "Low Risk":
        recommendations.append("Review module load and consider workload balancing support.")
    if pd.notna(admission_grade) and admission_grade < 120:
        recommendations.append("Provide foundational academic skills reinforcement.")
    if pd.notna(previous_grade) and previous_grade < 120:
        recommendations.append("Offer structured study-skills coaching and progress tracking.")
    if pd.notna(displaced) and displaced == 1:
        recommendations.append("Check whether transition or personal support services may be helpful.")
    if pd.notna(age_at_enrollment) and age_at_enrollment >= 25 and risk_level != "Low Risk":
        recommendations.append("Offer flexible support planning tailored to mature-student needs.")
    if pd.notna(row["prediction_confidence"]) and row["prediction_confidence"] < 0.50:
        recommendations.append("Low-confidence prediction: prioritise human review before action.")

    return list(dict.fromkeys(recommendations))


def prepare_input_dataframe(input_df: pd.DataFrame, feature_columns: list) -> pd.DataFrame:
    """
    Align any input frame to the model's expected feature schema.
    """
    df = input_df.copy()

    for col in feature_columns:
        if col not in df.columns:
            df[col] = np.nan

    df = df[feature_columns]
    return df


def predict_students(input_df: pd.DataFrame, pipeline, feature_columns: list) -> pd.DataFrame:
    """
    Predict outcomes, confidence, risk level, and recommendations.
    """
    aligned_df = prepare_input_dataframe(input_df, feature_columns)
    predicted_target = pipeline.predict(aligned_df)

    if hasattr(pipeline, "predict_proba"):
        predicted_proba = pipeline.predict_proba(aligned_df)
        class_labels = list(pipeline.classes_)
        confidence_scores = predicted_proba.max(axis=1)

        proba_df = pd.DataFrame(
            predicted_proba,
            columns=[f"prob_{label.lower()}" for label in class_labels]
        )
    else:
        confidence_scores = np.repeat(np.nan, len(predicted_target))
        proba_df = pd.DataFrame(index=aligned_df.index)

    output_df = aligned_df.copy().reset_index(drop=True)
    output_df["predicted_target"] = predicted_target
    output_df["prediction_confidence"] = confidence_scores
    output_df["risk_level"] = output_df.apply(
        lambda row: map_risk_level(
            row["predicted_target"],
            row["prediction_confidence"]
        ),
        axis=1
    )

    output_df["recommendations"] = output_df.apply(generate_recommendations, axis=1)
    output_df["recommendations_text"] = output_df["recommendations"].apply(
        lambda items: " | ".join(items)
    )

    if not proba_df.empty:
        output_df = pd.concat([output_df, proba_df], axis=1)

    return output_df


def infer_feature_groups(feature_columns: list) -> dict:
    """
    Group fields into cleaner sections for the manual form.
    """
    groups = {
        "Student Background": [],
        "Socioeconomic and Financial": [],
        "First Semester Academic": [],
        "Macro Context": [],
        "Other": []
    }

    for col in feature_columns:
        if col.startswith("curricular_units_1st_sem"):
            groups["First Semester Academic"].append(col)
        elif col in {
            "debtor",
            "tuition_fees_up_to_date",
            "scholarship_holder",
            "unemployment_rate",
            "inflation_rate",
            "gdp"
        }:
            if col in {"unemployment_rate", "inflation_rate", "gdp"}:
                groups["Macro Context"].append(col)
            else:
                groups["Socioeconomic and Financial"].append(col)
        elif col in {
            "marital_status",
            "application_mode",
            "application_order",
            "course",
            "daytime_evening_attendance",
            "previous_qualification",
            "previous_qualification_grade",
            "nacionality",
            "mothers_qualification",
            "fathers_qualification",
            "mothers_occupation",
            "fathers_occupation",
            "admission_grade",
            "displaced",
            "educational_special_needs",
            "gender",
            "age_at_enrollment",
            "international"
        }:
            groups["Student Background"].append(col)
        else:
            groups["Other"].append(col)

    return {k: v for k, v in groups.items() if v}


def create_manual_input_form(feature_columns: list, reference_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a manual-entry form using reference data defaults.
    """
    groups = infer_feature_groups(feature_columns)
    input_values = {}

    binary_like_columns = []
    for col in feature_columns:
        if pd.api.types.is_numeric_dtype(reference_df[col]):
            unique_values = sorted(reference_df[col].dropna().unique().tolist())
            if len(unique_values) <= 2 and set(unique_values).issubset({0, 1}):
                binary_like_columns.append(col)

    for group_name, group_columns in groups.items():
        with st.expander(group_name, expanded=True):
            cols = st.columns(2)

            for i, col in enumerate(group_columns):
                target_col = cols[i % 2]

                with target_col:
                    ref_series = reference_df[col]
                    label = col.replace("_", " ").title()

                    if col in binary_like_columns:
                        default_val = int(ref_series.mode().iloc[0]) if not ref_series.mode().empty else 0
                        input_values[col] = st.selectbox(
                            label,
                            options=[0, 1],
                            index=default_val,
                            key=f"manual_{col}"
                        )

                    elif pd.api.types.is_integer_dtype(ref_series):
                        median_val = int(round(ref_series.median()))
                        min_val = int(np.floor(ref_series.min()))
                        max_val = int(np.ceil(ref_series.max()))

                        input_values[col] = st.number_input(
                            label,
                            min_value=min_val,
                            max_value=max_val,
                            value=median_val,
                            step=1,
                            key=f"manual_{col}"
                        )

                    elif pd.api.types.is_float_dtype(ref_series):
                        median_val = float(ref_series.median())
                        min_val = float(ref_series.min())
                        max_val = float(ref_series.max())

                        input_values[col] = st.number_input(
                            label,
                            min_value=min_val,
                            max_value=max_val,
                            value=median_val,
                            step=0.1,
                            key=f"manual_{col}"
                        )

                    else:
                        options = sorted(ref_series.dropna().astype(str).unique().tolist())
                        default_val = options[0] if options else ""
                        input_values[col] = st.selectbox(
                            label,
                            options=options if options else [""],
                            index=0,
                            key=f"manual_{col}"
                        )

    return pd.DataFrame([input_values])


def result_download_frame(result_df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean frame for CSV download.
    """
    downloadable = result_df.copy()
    if "recommendations" in downloadable.columns:
        downloadable["recommendations"] = downloadable["recommendations"].apply(
            lambda x: " | ".join(x) if isinstance(x, list) else x
        )
    return downloadable


# =========================================================
# LOAD ASSETS
# =========================================================
try:
    metadata, pipeline, reference_df, feature_schema_df = load_model_bundle()
except Exception as exc:
    st.error(str(exc))
    st.stop()

DATA_VERSION = metadata["data_version"]
FEATURE_COLUMNS = metadata["feature_columns"]
TARGET_COL = metadata["target_column"]

FEATURE_COLUMNS = [col for col in FEATURE_COLUMNS if col in reference_df.columns]
reference_X = reference_df[FEATURE_COLUMNS].copy()


# =========================================================
# HEADER
# =========================================================
st.title("Smart Academic Planning with Machine Learning")
st.caption(
    "Predict student academic outcomes, identify risk level, and generate support recommendations."
)

col_a, col_b, col_c = st.columns(3)
col_a.metric("Model Version", DATA_VERSION.title())
col_b.metric("Input Features", len(FEATURE_COLUMNS))
col_c.metric("Reference Records", len(reference_df))

st.markdown(
    """
This app uses the saved machine learning pipeline from the notebook workflow to:
- predict whether a student is likely to **Graduate**, remain **Enrolled**, or **Dropout**
- convert that outcome into a **planning-oriented risk level**
- generate **transparent academic support recommendations**
"""
)


# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.header("Prediction Settings")
prediction_mode = st.sidebar.radio(
    "Choose prediction mode",
    options=["Single Student", "Batch CSV Upload"]
)

st.sidebar.markdown("### Model Details")
st.sidebar.write(f"**Data version:** {DATA_VERSION}")
st.sidebar.write(f"**Target column:** {TARGET_COL}")
st.sidebar.write(f"**Feature count:** {len(FEATURE_COLUMNS)}")


# =========================================================
# SINGLE STUDENT MODE
# =========================================================
if prediction_mode == "Single Student":
    st.subheader("Single Student Prediction")

    with st.form("single_student_form"):
        manual_input_df = create_manual_input_form(
            feature_columns=FEATURE_COLUMNS,
            reference_df=reference_X
        )

        submitted = st.form_submit_button("Predict Student Outcome")

    if submitted:
        result_df = predict_students(
            input_df=manual_input_df,
            pipeline=pipeline,
            feature_columns=FEATURE_COLUMNS
        )

        row = result_df.iloc[0]

        st.markdown("## Prediction Result")
        res1, res2, res3 = st.columns(3)
        res1.metric("Predicted Outcome", str(row["predicted_target"]))
        res2.metric("Risk Level", str(row["risk_level"]))
        res3.metric("Confidence", f"{row['prediction_confidence']:.2%}")

        probability_columns = [col for col in result_df.columns if col.startswith("prob_")]
        if probability_columns:
            st.markdown("### Class Probabilities")
            prob_display = pd.DataFrame({
                "Class": [col.replace("prob_", "").title() for col in probability_columns],
                "Probability": [row[col] for col in probability_columns]
            }).sort_values("Probability", ascending=False)
            st.dataframe(prob_display, use_container_width=True)

        st.markdown("### Recommended Actions")
        for item in row["recommendations"]:
            st.write(f"- {item}")

        with st.expander("View Input Record"):
            st.dataframe(manual_input_df, use_container_width=True)

        download_df = result_download_frame(result_df)
        st.download_button(
            label="Download Prediction as CSV",
            data=download_df.to_csv(index=False).encode("utf-8"),
            file_name="single_student_prediction.csv",
            mime="text/csv"
        )


# =========================================================
# BATCH CSV MODE
# =========================================================
else:
    st.subheader("Batch CSV Upload")

    st.markdown(
        """
Upload a CSV containing the model input columns.  
Extra columns are ignored. Missing required columns will be added as empty values, but better results come from providing all expected fields.
"""
    )

    template_path = APP_DIR / f"student_input_template_{DATA_VERSION}.csv"
    if template_path.exists():
        with open(template_path, "rb") as f:
            st.download_button(
                label="Download Blank Input Template",
                data=f.read(),
                file_name=template_path.name,
                mime="text/csv"
            )

    uploaded_file = st.file_uploader("Upload student input CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            uploaded_df = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Could not read uploaded CSV: {exc}")
            st.stop()

        st.markdown("### Uploaded Data Preview")
        st.dataframe(uploaded_df.head(), use_container_width=True)

        missing_cols = [col for col in FEATURE_COLUMNS if col not in uploaded_df.columns]
        extra_cols = [col for col in uploaded_df.columns if col not in FEATURE_COLUMNS]

        info1, info2 = st.columns(2)
        info1.metric("Uploaded Rows", len(uploaded_df))
        info2.metric("Missing Required Columns", len(missing_cols))

        with st.expander("Column Check"):
            st.write("**Missing required columns:**")
            st.write(missing_cols if missing_cols else "None")

            st.write("**Extra uploaded columns ignored by model:**")
            st.write(extra_cols if extra_cols else "None")

        if st.button("Run Batch Prediction"):
            result_df = predict_students(
                input_df=uploaded_df,
                pipeline=pipeline,
                feature_columns=FEATURE_COLUMNS
            )

            st.markdown("## Batch Prediction Results")
            st.dataframe(result_df.head(20), use_container_width=True)

            st.markdown("### Risk Summary")
            risk_summary = (
                result_df.groupby("risk_level")
                .agg(
                    students=("risk_level", "count"),
                    avg_confidence=("prediction_confidence", "mean")
                )
                .reset_index()
            )
            risk_summary["avg_confidence"] = risk_summary["avg_confidence"].round(4)
            st.dataframe(risk_summary, use_container_width=True)

            st.markdown("### Predicted Outcome Distribution")
            outcome_counts = result_df["predicted_target"].value_counts()

            st.bar_chart(outcome_counts)

            st.markdown("### Risk Level Distribution")
            risk_counts = result_df["risk_level"].value_counts()
            st.bar_chart(risk_counts)

            download_df = result_download_frame(result_df)
            st.download_button(
                label="Download Batch Predictions as CSV",
                data=download_df.to_csv(index=False).encode("utf-8"),
                file_name="batch_student_predictions.csv",
                mime="text/csv"
            )


# =========================================================
# FOOTER
# =========================================================
with st.expander("Project Notes"):
    st.markdown(
        """
**Workflow**
1. Data loading and cleaning  
2. Exploratory data analysis  
3. Baseline model training and selection  
4. Explainability and recommendation logic  
5. Streamlit preparation and app deployment  

**Model output mapping**
- `Dropout` → High Risk  
- `Enrolled` → Medium Risk  
- `Graduate` → Low Risk, unless confidence is weak  

**Recommendation approach**
Recommendations are rule-based on top of model predictions so they remain transparent and easy to interpret.
"""
    )