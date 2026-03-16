# Smart Academic Planning with Machine Learning



A machine learning project that predicts student academic outcomes, identifies academic risk levels, and generates actionable support recommendations through an interactive Streamlit app.


## Overview



This project was built to support smarter academic planning by using machine learning to predict student outcomes and translate those predictions into practical intervention guidance.



The system analyses student background, financial, and first-semester academic indicators to predict whether a student is likely to:


 - **Graduate**
 -**Remain Enrolled**
 - **Drop Out**

To make the project more useful in a real academic support setting, the model output is then converted into planning-oriented risk levels and paired with transparent recommendation logic.

---

## Problem Statement



Academic institutions often struggle to identify at-risk students early enough for meaningful intervention. Manual review can be slow, inconsistent, and difficult to scale.


This project addresses that challenge by building a workflow that:


 - predicts student outcome risk from structured data
 - supports earlier intervention through an **early-intervention dataset**
 - highlights important predictive drivers
 - generates actionable academic support recommendations
 - provides both **single-student** and **batch CSV** prediction workflows in Streamlit

---



## Objectives



 - load and clean the student academic success dataset
 - explore target imbalance and key predictive features
 - build and compare multiple baseline classification models
 - select the best-performing model using class-sensitive metrics
 - interpret model behaviour through feature importance
 - map predictions into academic risk levels
 - generate transparent rule-based support recommendations
 - deploy the final workflow in a Streamlit app

---

## Dataset

This project uses a structured student outcomes dataset containing demographic, academic, and financial features, with a three-class target:

 - **Graduate**
 - **Enrolled**
 - **Dropout**

Two modelling views are created:

### 1. Full cleaned dataset

Includes all cleaned features.

### 2. Early-intervention dataset

Removes second-semester variables so the model better reflects a realistic early-support use case.

---

## Project Workflow

### 1. Data Loading and Cleaning

 - load the raw CSV
 - inspect structure, missing values, and duplicates
 - standardise column names into `snake_case`
 - create an early-intervention dataset
 - save cleaned datasets for downstream use

### 2. Exploratory Data Analysis
 - inspect target class balance
 - compare feature patterns across target groups
 - review numeric feature distributions
 - explore feature relationships linked to student outcomes

### 3. Baseline Modelling
 - prepare features and target
 - split training and test data
 - build preprocessing pipelines
 - train multiple baseline classification models
 - compare performance using macro F1 and other metrics
 - save the best model and metadata

### 4. Explainability and Recommendation Logic
 - generate outcome predictions and confidence scores
 - estimate feature importance
 - map predicted outcomes into academic risk levels
 - create rule-based intervention recommendations

### 5. Streamlit Preparation and Deployment
 - create reusable prediction helper functions
 - support single-student and batch prediction
 - prepare template CSV files for upload-based inference
 - build the final Streamlit application

---

## Models Used

The baseline modelling stage compares multiple classifiers, including:

 - Logistic Regression
 - Decision Tree
 - Random Forest
 - Gradient Boosting



The best model is selected using **macro F1** as the primary comparison metric, because the target classes are imbalanced.



Additional evaluation includes:
 - Accuracy
 - Weighted F1
 - Dropout Recall
 - Confusion Matrix
 - Classification Report


---

## Risk Mapping Logic

Predicted model outcomes are translated into academic planning risk levels:

 - **Dropout** → **High Risk**
 - **Enrolled** → **Medium Risk**
 - **Graduate** → **Low Risk**
 - **Graduate with weak confidence** → **Medium Risk**

This makes the system more useful for intervention planning rather than only classification.


---

## Recommendation Engine

A rule-based recommendation layer sits on top of the model predictions.

Examples of recommendation logic include:

 - financial support review for students with tuition issues or debtor status
 - tutoring support for weak first-semester approval counts
 - structured revision plans for lower academic performance
 - workload review for students with demanding first-semester enrolment loads
 - flexible support planning for mature students
 - human review for low-confidence predictions

This design keeps the final outputs transparent and explainable.
---

## Streamlit App Features



The app provides two prediction modes:


### Single Student Prediction
 - manual form input
 - predicted outcome
 - confidence score
 - academic risk level
 - support recommendations

### Batch CSV Upload
 - upload multiple student records
 - generate batch predictions
 - risk-level summary
 - downloadable prediction output CSV

---

## Project Structure

```text

Academic-Risk-Prediction-and-Intervention/
│
├── app.py
├── requirements.txt
├── data.csv
│
├── processed_data/
│   ├── student_outcomes_clean.csv
│   └── student\_outcomes\_early\_intervention.csv
│
├── model\artifacts/
│   ├── best_model_early.joblib
│   ├── best_model_early_metadata.json
│   └── ...
│
├── results/
│   ├── baseline_results_early.csv
│   ├── classification_report_best_early.csv
│   ├── feature_importance_early.csv
│   ├── prediction_outputs_early.csv
│   ├── intervention_report_early.csv
│   └── risk_summary_early.csv
│
├── app\_assets/
│   ├── student_input_template_early.csv
│   ├── feature_schema_early.csv
│   ├── demo_batch_with_predictions_early.csv
│   └── app_summary_early.json
│
└── notebooks/
    ├── 01_data_loading_and_cleaning.ipynb
    ├── 02_exploratory_data_analysis.ipynb
    ├── 03_modeling_baselines.ipynb
    ├── 04_explainability_and_recommendations.ipynb
    └── 05_streamlit_prep.ipynb

```

