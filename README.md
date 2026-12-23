# ConnectTel | Telecom Churn Prediction & Retention Strategy

An end-to-end machine learning and business analytics project that identifies customers at risk of churn, explains the factors associated with customer attrition, and translates predictive insights into targeted retention priorities through an interactive Streamlit dashboard.

## Business Problem

Telecom providers must identify potential churners before they leave, particularly high-value customers who may not raise complaints. With limited retention capacity, predicting churn alone is not enough: teams also need to understand risk drivers, prioritize customers by commercial value and select appropriate interventions.

ConnectTel addresses four core questions:

- **Who is at risk?** Estimate and rank customer-level churn probabilities.
- **Why might customers leave?** Examine segment-level patterns, service quality and model explanations.
- **Who should receive attention first?** Combine churn risk with average revenue per user (ARPU).
- **How should teams respond?** Compare contact-capacity scenarios and map observed drivers to retention actions.

## Dataset

| Attribute | Value |
| --- | --- |
| Customer records | 25,000 |
| Original columns | 36 |
| Churned customers | 10,357 (41.43%) |
| Non-churned customers | 14,643 (58.57%) |
| Target | `is_churn` (binary classification) |
| Model predictors | 37, including 5 engineered features |
| Training / comparison test split | 20,000 / 5,000 |

The dataset covers demographics, plans and contracts, tenure, billing, usage, network quality, complaints, digital engagement, payment behaviour, ARPU, Net Promoter Score (NPS) and service ratings.

The original dataset is not included in this repository because its redistribution permissions have not been verified and it may contain sensitive customer information.

The repository contains the source code, analytical methodology, aggregate results and visualizations.Users must obtain an authorized copy of the dataset
to reproduce the complete analytical workflow.

## Analytical Workflow

| Phase | Implementation |
| --- | --- |
| Data validation & exploration | Schema checks, missing values, duplicate checks, SQLite raw snapshot, Python/SQL descriptive analysis and visualizations |
| Feature engineering | Five derived predictors covering charges per tenure month, overage ratio, previous complaints, recent complaint share and digital activity |
| Preprocessing | Stratified 80/20 split, one-hot encoding, numeric standardization and training-only random oversampling |
| Model development | Logistic Regression, Random Forest and CatBoost; five-fold stratified hyperparameter tuning using average precision |
| Evaluation & calibration | Classification metrics, confusion matrices, ROC and precision–recall curves, sigmoid probability calibration and out-of-fold threshold selection |
| Explainability | CatBoost feature importance, permutation importance and top three SHAP-based drivers per scored customer |
| Retention intelligence | Silent churn, customer value prioritization, segment-level drivers, regional QoS, contact capacity and driver-to-action mapping |
| Reporting & handoff | SQLite audit tables, business reports, Streamlit dashboard, monitoring reference statistics and technical handoff |

The modeling pipeline excludes customer identifiers, the target, retention-offer acceptance and competitor-offer receipt from predictors. Encoding, scaling and resampling are fitted within training partitions or training folds.

## Model Evaluation

Three classification models were tuned and compared using five-fold training cross-validation. CatBoost ranked highest by mean cross-validation average precision.

| Tuned model | Mean CV PR-AUC | Mean CV ROC-AUC |
| --- | ---: | ---: |
| **CatBoost** | **0.5699** | **0.6573** |
| Random Forest | 0.5540 | 0.6435 |
| Logistic Regression | 0.5478 | 0.6403 |

### Selected model: Tuned CatBoost

Recorded evaluation on the 5,000-customer comparison test cohort at a threshold of 0.50 (before calibration):

| Metric | Result |
| --- | ---: |
| ROC-AUC | 0.6544 |
| PR-AUC (average precision) | 0.5748 |
| Accuracy | 60.38% |
| Precision | 51.94% |
| Recall | 58.18% |
| F1-score | 0.5488 |

Sigmoid calibration reduced the Brier score from **0.2309 to 0.2252**, indicating an improvement in probability accuracy on the same evaluation cohort.

<img width="832" height="720" alt="tuned_catboost_confusion_matrix" src="https://github.com/user-attachments/assets/d92bbfce-af14-49e6-81b5-65fc9bab5100" />


## Business Findings

- **Silent churn:** 4,810 customers churned without recorded complaint evidence, representing **46.44% of all churners**. Complaint-based outreach alone would miss a substantial portion of this group.
- **High-risk, high-value customers:** Of 5,000 scored customers, 692 met the P1 priority criteria (high churn risk and ARPU at or above the scored population's 75th percentile). They represent **22.62% of total scored ARPU**, not confirmed revenue loss.
- **Model risk signals:** NPS, tenure, recent service rating and network issues were the strongest permutation-importance features in the recorded analysis. They describe predictive associations, not proven causes.
- **Regional QoS:** Recent network issues were higher among churners across the five region groups, but the observed separation was very small.
- **Operational trade-off:** The provisional F1-maximizing threshold of approximately 0.29766, selected from training out-of-fold probabilities, captured **88.89% of actual churners** in the evaluation cohort while flagging 80.10% of customers. Precision was 45.97%, highlighting the need to balance coverage with contact capacity.

### Customer Retention Priorities

| Priority | Risk / value profile | Customers |
| --- | --- | ---: |
| P1 | High risk + high value | 692 |
| P2 | High risk + standard value | 3,313 |
| P3 | Lower risk + high value | 558 |
| P4 | Lower risk + standard value | 437 |

The retention framework creates queues and action recommendations for human review. Suggested responses cover service quality, billing and payment, complaints, engagement and customer lifecycle needs. No automatic offers or customer contacts are executed.

<img width="1280" height="880" alt="threshold_metrics_curve" src="https://github.com/user-attachments/assets/f4904527-6431-48a7-9746-7fa96b44b8ab" />


## Interactive Dashboard

The Streamlit dashboard brings together model outputs and business reports in 11 analytical views:

| Business intelligence | Model & retention operations |
| --- | --- |
| Executive Overview | Retention Operations |
| Business Insights | Threshold & Capacity |
| Customer Risk | Retention Actions |
| Silent Churn | Model Performance |
| Segment Intelligence | Model Explainability |
| Network & QoS | |

It supports reviewing customer risk, exploring churn patterns, comparing threshold and capacity scenarios, and inspecting customer-level model explanations. The dashboard is a local analytical interface using saved project data and reports, not a live production scoring service.

## Technologies

- **Programming and data analysis:** Python, Pandas, NumPy, SciPy
- **Machine learning:** Scikit-learn, CatBoost, Joblib
- **Explainability:** CatBoost SHAP values and permutation importance
- **Database:** SQLite, SQL
- **Visualization and dashboard:** Matplotlib, Plotly, Streamlit
- **Excel data dictionary:** OpenPyXL

## Repository Structure

```text
ConnectTel-Churn/
├── src/                       # Modular analytics and ML implementation
├── sql/                       # SQL workflows and audit queries
├── ui/
│   └── connecttel_dashboard.py
├── outputs/                   # Model, evaluation and technical artifacts
├── reports/                   # Business analysis and retention reports
├── main.py                    # Dataset validation and SQLite initialization
├── build_features.py
├── preprocess_data.py
├── train_model.py
├── tune_model.py
├── evaluate_model.py
├── launch_dashboard.py
├── audit_project.py
└── README.md
```

Additional entry-point scripts implement calibration, explainability, scoring, business analysis and technical handoff. The structure above is abbreviated.

## Getting Started

### 1. Set up the environment

Run the commands below from the extracted or cloned project root. A Python 3.12 virtual environment is a suggested starting point; dependency versions should be validated for the final publishing environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install pandas numpy scipy scikit-learn catboost joblib openpyxl matplotlib plotly streamlit
```

### 2. Launch the dashboard

Ensure the authorized raw CSV and the required saved CSV/JSON artifacts in `outputs/` and `reports/` are available locally.

```powershell
python -m streamlit run ui/connecttel_dashboard.py
```

### 3. Reproduce the pipeline

With the source data and dictionary in place, execute the stages in order from the project root. Stop and resolve any stage error before continuing.

The supplied source snapshot requires three runner import corrections before full regeneration: `src.eda` to `src.exploratory_analysis`, `src.preprocessing` to `src.data_preprocessing`, and `src.final_business_summary` to `src.business_summary`.

```powershell
python main.py
python analyze_exploratory_data.py
python build_features.py
python preprocess_data.py
python train_model.py
python tune_model.py
python evaluate_model.py
python calibrate_probabilities.py
python analyze_model_thresholds.py
python explain_model.py
python score_customers.py
python explain_customers.py
python build_retention_strategy.py
python check_production_readiness.py
python prepare_production_handoff.py

python analyze_silent_churn.py
python prioritize_customers.py
python analyze_segment_churn_drivers.py
python analyze_region_qos_churn.py
python analyze_operational_thresholds.py
python map_retention_actions.py
python build_business_summary.py
python audit_project.py
```

Regenerate model artifacts using a consistent dependency environment rather than relying on serialized models from an incompatible library version.

## Project Validation & Limitations

The recorded final project audit reports **15/15 required artifact checks** and **8/8 business requirement checks** passed. The technical readiness stage also records 8/8 checks passed. These are workflow completion checks, not evidence of production readiness or perfect predictive performance.

- Model performance is moderate. The comparison test cohort was reused after the baseline comparison; independent temporal or external validation is still required.
- Observation and churn-event dates are unavailable, so prediction-time feature availability and temporal ordering cannot be fully proven.
- SHAP values and segment-level statistical differences explain predictions and associations, not causal effects.
- The operational threshold requires actual capacity, treatment cost and success-rate inputs before approval.
- No real retention uplift, revenue savings or production drift assessment has been established. The project provides monitoring baselines and a human-review framework, not a deployed retention system.

## Business Value

ConnectTel demonstrates how machine learning can be integrated with SQL analytics, explainability, segmentation and business reporting to support evidence-based customer retention decisions. The workflow connects predictive risk with commercial prioritization and operational planning, making the analysis useful beyond standalone classification metrics.
