# When Transaction Value and Relationship Signals Diverge: Review Activity, Push Notification Consent, and Repeat Purchasing in Pet E-Commerce

## Description

This repository contains the analysis code used to support reproducibility for a study of relationship-signal configurations and retrospective outcome differentiation in pet e-commerce.

The study examines whether observable early relationship signals provide additional information beyond early transaction value, and whether higher-value customers with neither recorded signal differ in subsequent fourth-purchase outcomes.

![Research framework](Figure%201.png)

The analysis follows a three-stage framework: transaction-value identification, relationship-signal configuration analysis, and retrospective within-subgroup outcome differentiation.

## Research Framework

This study employs a three-stage customer differentiation framework based on early transaction value and observable relationship signals.

The analytical sample consists of 7,516 customers who completed their first three purchases.

| Early order value | Recorded signals | N |
|---|---|---:|
| Higher | At least one | 3,012 |
| Higher | Neither | 746 |
| Lower | At least one | 2,965 |
| Lower | Neither | 793 |

## Core Variable Definitions

### Observed Fourth-Purchase Outcome

- `survive_yn = 1`: fourth purchase observed.
- `survive_yn = 0`: fourth purchase not observed.
- `noncompletion_yn = 1 - survive_yn`.

The existing variable `churn_yn` also represents observed fourth-purchase non-completion.

### Observable Relationship Signals

Two binary signals are derived from records associated with the first three purchases:

- `review_written_yn`: review writing.
- `push_notification_consent_yn`: push notification consent.

Four signal configurations are examined: neither signal, review only, push only, and both signals.

The signal count is calculated as:

`engagement_count = review_written_yn + push_notification_consent_yn`

Customers are further distinguished according to whether they have at least one recorded signal or neither signal.

### Early Transaction Value

Early transaction value (`order_unit_price`) represents the average order amount across the first three purchases.

The sample median (KRW 36,760.17) is used to distinguish higher- and lower-value customers. An ln(1 + x) transformation is applied when transaction value is used as a continuous regression covariate.

## Analysis Structure

### Stage 1: Value and Relationship Signal Differentiation

- **RQ1:** Examine associations between relationship signal configurations and observed fourth-purchase non-completion.
- **RQ2:** Compare fourth-purchase outcomes between higher-value customers with neither recorded signal and those with at least one recorded signal.
- Assess the incremental predictive information provided by review writing and push notification consent beyond early transaction value and purchase intervals.

### Stage 2: Purchasing Characteristics among Higher-Value Customers

Examine behavioral characteristics associated with the absence of both recorded relationship signals among higher-value customers (N = 3,758).

- **RQ3:** Initial purchase breadth (single-category versus multi-category purchasing).
- **Exploratory analysis:** Private-brand purchasing (`pb_purchase_yn`).

### Stage 3: Within-Subgroup Outcome Differentiation

Retrospectively classify fourth-purchase outcomes among higher-value customers with neither recorded signal (N = 746).

- **Models:** LR, DT, RF, LightGBM, and MLP.
- **Evaluation:** AUROC, PR-AUC, Precision@20%, Lift@20%, and Brier score.
- **Framework comparison:** Random-subset, global, information-matched, and subgroup-specific models.
- **Interpretation:** SHAP-based analysis of behavioral feature importance.

## Implementation

- Classification: `Study_2/survival_prediction/prediction_exam.py`
- Shared utilities: `Study_2/survival_prediction/stage3_modeling_utils.py`
- Framework comparison for Table 13: `Study_2/survival_prediction/framework_baseline.py`
- SHAP analysis: `Study_2/survival_prediction/LR_model_shap.py`

Existing code identifiers and directory names are retained for reproducibility.

### Execution Order and Input Data

The main input file is:

```text
output/pet_data_clean_all_variables.csv
```

The underlying raw dataset is available from the following Zenodo record:

- [Zenodo dataset record](https://doi.org/10.5281/zenodo.16296754)

The local raw customer-level dataset is not included in this repository. The cleaned CSV above is the expected input after data preparation.

Run the analyses in the following order:

1. Run `Data preprocessing/data_cleaning.py` to create the cleaned customer-level file above.
2. Run the Study 1 hypothesis and supplementary analyses, including `Study_1/Hypothesis Exam/hypothesis_exam_H1.py`, `Study_1/Hypothesis Exam/hypothesis_exam_H2.py`, `Study_1/supplementary_analysis/h1_signal_configuration_and_incremental_value.py`, and `Study_1/supplementary_analysis/signal_incremental_information.py`.
3. Run the Study 2A analyses, including `Study_2/Hypothesis Exam/hypothesis_exam_H3.py` and `Study_2/Hypothesis Exam/exploratory_pb_purchase_hvle.py`.
4. Run `Study_2/survival_prediction/prediction_exam.py` for the Stage 3 multi-model retrospective outcome differentiation analysis.
5. Run `Study_2/survival_prediction/framework_baseline.py` for the Table 13 framework comparison. When running it from the repository root, pass the input file explicitly:

   ```text
   python Study_2/survival_prediction/framework_baseline.py --data output/pet_data_clean_all_variables.csv
   ```

   The script first performs single-seed grid search for hyperparameter selection and then evaluates the selected candidates using repeated stratified five-fold cross-validation.
6. Run `Study_2/survival_prediction/LR_model_shap.py` for the LR-based SHAP interpretation.

The scripts use the cleaned CSV as the common customer-level input. Intermediate and result files are written to the relevant `output/` subdirectories when configured by the individual scripts.

### Software Environment

The analyses were developed and tested with:

```text
Python 3.11.9
pandas 2.2.3
NumPy 1.26.4
SciPy 1.13.1
statsmodels 0.14.4
scikit-learn 1.5.2
LightGBM 4.5.0
SHAP 0.46.0
```

## Project Structure

```text
.
|-- Data preprocessing/
|   |-- data_cleaning.py
|   |-- Data_cleaning_detail.py
|   `-- order_unit_price_count.py
|
|-- Study_1/
|   |-- Hypothesis Exam/
|   |   |-- quadrant_utils.py
|   |   |-- hypothesis_exam_H1.py
|   |   `-- hypothesis_exam_H2.py
|   |
|   `-- supplementary_analysis/
|       |-- h1_signal_configuration_and_incremental_value.py
|       |-- signal_incremental_information.py
|       `-- value_engagement_interaction.py
|
|-- Study_2/
|   |-- quadrant_utils.py
|   |
|   |-- Hypothesis Exam/
|   |   |-- hypothesis_exam_H3.py
|   |   `-- exploratory_pb_purchase_hvle.py
|   |
|   `-- survival_prediction/
|       |-- stage3_modeling_utils.py
|       |-- prediction_exam.py
|       |-- framework_baseline.py
|       `-- LR_model_shap.py
|
|-- robustness_exam/
|   |-- robustness_exam_H2.py
|   |-- robustness_exam_H3.py
|   `-- robustness_exam_H4.py
|
|-- output/
|
`-- README.md
```

## Conclusion

Based on the above results, this study proposes a customer management framework of **transaction value identification, relationship-signal configuration analysis, and retrospective within-subgroup outcome differentiation**. This framework can provide a basis for pet e-commerce platforms to further differentiate higher-value customers and optimize the allocation of limited customer management resources.

