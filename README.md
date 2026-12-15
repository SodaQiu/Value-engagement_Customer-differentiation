# When Transaction Value and Relationship Signals Diverge: Review Activity, Push Notification Consent, and Repeat Purchasing in Pet E-Commerce

## Description

This repository contains the analysis code supporting the reproducibility of a study on early transaction value, observable relationship signals, and repeat purchasing in pet e-commerce.

![Research framework](Figure%201.png)

## Research Framework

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
- **Stage 3:** Retrospective outcome differentiation within higher-value customers with neither recorded signal, including model comparison, framework comparison, and SHAP interpretation.

## Data Source and Preprocessing

### Data Source

The original dataset is publicly available at:

[Zenodo Dataset](https://doi.org/10.5281/zenodo.16296754)

Download the original dataset and configure the input path in `Data preprocessing/data_cleaning.py`.

The raw dataset is not included in this repository.

### Data Preprocessing

The data preparation and sample selection process includes:

1. Raw data cleaning and invalid record removal.
2. Missing value processing and variable encoding.
3. Early purchasing and behavioral feature construction.
4. Cleaned customer-level dataset (N = 35,086).
5. Selection of customers completing their first three purchases (N = 7,516).
6. Identification of higher-value customers (N = 3,758).
7. Identification of higher-value customers with neither recorded signal (N = 746).

The cleaned customer-level dataset serves as the common analytical input:

`output/pet_data_clean_all_variables.csv`

## Core Variable Definitions

### Fourth-Purchase Outcome

- `survive_yn = 1`: Fourth purchase observed.
- `survive_yn = 0`: Fourth purchase not observed.
- `noncompletion_yn = 1 - survive_yn`.

The existing variable `churn_yn` also represents fourth-purchase non-completion.

### Observable Relationship Signals

- `review_written_yn`: Review writing.
- `push_notification_consent_yn`: Push notification consent.

Both indicators were defined in the original dataset using information available by the completion of the third purchase. Exact timestamps were unavailable.

Four signal configurations are examined: neither signal, review only, push only, and both signals.

### Early Transaction Value

Early transaction value (`order_unit_price`) is measured as mean order value across the first three purchases.

The sample median (KRW 36,760.17) distinguishes higher- and lower-value customers. An ln(1 + x) transformation is applied when transaction value is used as a continuous regression covariate.

## Project Structure

```text
.
├── Figure 1.png
├── Data preprocessing/
│   ├── data_cleaning.py
│   ├── Data_cleaning_detail.py
│   └── order_unit_price_count.py
├── Study_1/
│   ├── Hypothesis Exam/
│   │   ├── quadrant_utils.py
│   │   ├── hypothesis_exam_H1.py
│   │   └── hypothesis_exam_H2.py
│   └── supplementary_analysis/
│       ├── h1_signal_configuration_and_incremental_value.py
│       ├── signal_incremental_information.py
│       └── value_engagement_interaction.py
├── Study_2/
│   ├── quadrant_utils.py
│   ├── Hypothesis Exam/
│   │   ├── hypothesis_exam_H3.py
│   │   └── exploratory_pb_purchase_hvle.py
│   └── survival_prediction/
│       ├── stage3_modeling_utils.py
│       ├── prediction_exam.py
│       ├── framework_baseline.py
│       └── LR_model_shap.py
├── robustness_exam/
│   ├── robustness_exam_H2.py
│   ├── robustness_exam_H3.py
│   └── robustness_exam_H4.py
├── output/
└── README.md
```

Existing code identifiers and directory names are retained for reproducibility.

## Software Environment

The analyses were developed and tested with:

```text
Python         3.11.9
pandas         2.2.3
NumPy          1.26.4
SciPy          1.13.1
statsmodels    0.14.4
scikit-learn   1.5.2
LightGBM       4.5.0
SHAP           0.46.0
```

## Execution Order

| Step | Script or directory | Analysis |
|---|---|---|
| 1 | `data_cleaning.py` | Data preprocessing |
| 2 | `Study_1/Hypothesis Exam/` | Relationship-signal analysis |
| 3 | `Study_1/supplementary_analysis/` | Signal configurations and incremental information |
| 4 | `Study_2/Hypothesis Exam/` | Initial purchase breadth and private-brand purchasing |
| 5 | `prediction_exam.py` | Classification model comparison |
| 6 | `framework_baseline.py` | Training framework comparison |
| 7 | `LR_model_shap.py` | SHAP interpretation |
| 8 | `robustness_exam/` | Robustness analyses |

The framework comparison uses grid search (seed = 42)
followed by 20 repetitions of stratified five-fold
cross-validation (seeds 42–61).

Run the framework comparison from the repository root:

```bash
python Study_2/survival_prediction/framework_baseline.py --data output/pet_data_clean_all_variables.csv
```

## Results

Selected results corresponding to the manuscript tables are
provided in the `output/` directory.
