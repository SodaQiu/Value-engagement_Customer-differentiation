# When Transaction Value and Relationship Signals Diverge: Reviews, Push Consent, and Repeat Purchasing in Pet E-Commerce

## Description

This repository contains the analysis code supporting a study of early transaction value, observable relationship signals, and repeat purchasing in pet e-commerce.

![Research framework](Figure%201.png)

## Research framework

The analytical sample consists of 7,516 customers who completed their first three purchases.

| Early order value | Recorded signals | N |
|---|---|---:|
| Higher | At least one | 3,012 |
| Higher | Neither | 746 |
| Lower | At least one | 2,965 |
| Lower | Neither | 793 |

The analysis follows three stages:

- **Stage 1:** Relationship-signal configurations, fourth-purchase outcomes, and incremental information beyond early transaction value and purchase intervals.
- **Stage 2:** Purchasing characteristics associated with the absence of both relationship signals among higher-value customers.
- **Stage 3:** Outcome differentiation within higher-value customers with neither recorded relationship signal, including model comparison, within-subgroup feature analysis, Global-versus-subgroup comparison, and SHAP interpretation.

## Data source and preprocessing

The original dataset is publicly available through [Zenodo](https://doi.org/10.5281/zenodo.16296754), consistent with the manuscript's Data Availability Statement.

The raw dataset is not included in this repository. The common analytical input after preprocessing is:

```text
output/pet_data_clean_all_variables.csv
```

## Core variables

- `survive_yn = 1`: fourth purchase observed.
- `survive_yn = 0`: fourth purchase not observed.
- `noncompletion_yn = 1 - survive_yn`.
- `review_written_yn`: review-writing signal.
- `push_notification_consent_yn`: push-notification consent signal.
- `order_unit_price`: mean order value across the first three purchases.

Review writing and push notification consent were recorded during the first three purchases, prior to the fourth-purchase outcome. Exact timestamps for these signals were unavailable.

Stage 3 feature definitions are shared through `Study_2/survival_prediction/stage3_modeling_utils.py`.

## Analysis scripts

| Script | Purpose |
|---|---|
| `Study_1/Hypothesis Exam/` | Relationship-signal analyses |
| `Study_1/supplementary_analysis/` | Signal configurations and incremental information |
| `Study_2/Hypothesis Exam/` | Initial purchase breadth and private-brand purchasing |
| `Study_2/survival_prediction/prediction_exam.py` | Classification model comparison |
| `Study_2/survival_prediction/global_vs_subgroup_experiment.py` | Standalone Global-versus-subgroup LR comparison |
| `Study_2/survival_prediction/within_subgroup_incremental_analysis.py` | Within-subgroup incremental feature analysis |
| `Study_2/survival_prediction/LR_model_shap.py` | SHAP interpretation |
| `robustness_exam/` | Robustness analyses |

## Software environment

The analyses were developed and tested with Python 3.11.9 and the following packages:

```text
pandas 2.2.3
NumPy 1.26.4
SciPy 1.13.1
statsmodels 0.14.4
scikit-learn 1.5.2
LightGBM 4.5.0
SHAP 0.46.0
openpyxl 3.1.5
threadpoolctl 3.5.0
```

## Execution order

1. Prepare `output/pet_data_clean_all_variables.csv` using the data-preprocessing workflow.
2. Run the Stage 1 and Stage 2 analyses.
3. Run the Stage 3 model comparison:

   ```bash
   python Study_2/survival_prediction/prediction_exam.py
   ```

4. Run the standalone Global-versus-subgroup comparison:

   ```bash
   python Study_2/survival_prediction/global_vs_subgroup_experiment.py
   ```

5. Run the within-subgroup incremental feature analysis and SHAP analysis as required.

The Global-versus-subgroup analysis uses 20 repetitions of stratified five-fold cross-validation with split seeds 42 to 61. Both models are evaluated on the target subgroup. The final comparison trains Global LR on the full training fold and subgroup-specific LR on the subgroup-specific training observations.
