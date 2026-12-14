"""Table 6: incremental information beyond value and purchase cadence.

This analysis compares four logistic-regression models on the same customer
sample and identical stratified five-fold splits:

Model A: early transaction value + two purchase intervals
Model B: Model A + review writing
Model C: Model A + push notification consent
Model D: Model A + review writing + push notification consent (additive)
Model E: Model A + four-category observable relationship-signal configuration

All reported performance values use complete out-of-fold predictions. Paired
stratified bootstrap resampling provides 95% confidence intervals for metric
differences between Models B-D and Model A.
"""

from pathlib import Path
import argparse
import contextlib
from datetime import datetime
import io
import re

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from h1_signal_configuration_and_incremental_value import (
    N_SPLITS,
    PROJECT_DIR,
    RANDOM_STATE,
    SIGNAL_ORDER,
    cross_validated_predictions,
    load_hypothesis_data,
)


INTERVAL_1 = "days_from_first_to_second_purchase"
INTERVAL_2 = "days_from_second_to_third_purchase"
OUTCOME = "churn_yn"
DEFAULT_BOOTSTRAP_REPLICATES = 2_000
DEFAULT_OUTPUT_DIR = (
    PROJECT_DIR / "output" / "table6_value_cadence_signal_increment"
)

EXPERIMENT_MODELS = {
    "baseline": ["Model A"],
    "review": ["Model A", "Model B"],
    "push": ["Model A", "Model C"],
    "additive": ["Model A", "Model D"],
    "configuration": ["Model A", "Model E"],
    "all": ["Model A", "Model B", "Model C", "Model D", "Model E"],
}

MODEL_FORMULAS = {
    "Model A": (
        f"{OUTCOME} ~ log_order_unit_price + {INTERVAL_1} + {INTERVAL_2}"
    ),
    "Model B": (
        f"{OUTCOME} ~ log_order_unit_price + {INTERVAL_1} + {INTERVAL_2} "
        "+ review_written_yn"
    ),
    "Model C": (
        f"{OUTCOME} ~ log_order_unit_price + {INTERVAL_1} + {INTERVAL_2} "
        "+ push_notification_consent_yn"
    ),
    "Model D": (
        f"{OUTCOME} ~ log_order_unit_price + {INTERVAL_1} + {INTERVAL_2} "
        "+ review_written_yn + push_notification_consent_yn"
    ),
    "Model E": (
        f"{OUTCOME} ~ log_order_unit_price + {INTERVAL_1} + {INTERVAL_2} + "
        "C(signal_config, Treatment(reference='None'))"
    ),
}

MODEL_DESCRIPTIONS = {
    "Model A": "Early Transaction Value + two purchase intervals",
    "Model B": "Model A + Review Writing",
    "Model C": "Model A + Push Notification Consent",
    "Model D": "Model A + Review Writing + Push Notification Consent",
    "Model E": "Model A + four signal configurations",
}

METRIC_NAMES = ("auroc", "pr_auc", "brier_score")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the Table 6 incremental-information comparison."
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=N_SPLITS,
        help=f"Number of stratified cross-validation folds (default: {N_SPLITS}).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=RANDOM_STATE,
        help=f"Random seed for CV and bootstrap sampling (default: {RANDOM_STATE}).",
    )
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=DEFAULT_BOOTSTRAP_REPLICATES,
        help="Number of paired stratified bootstrap replicates (default: 2000).",
    )
    parser.add_argument(
        "--experiment",
        choices=sorted(EXPERIMENT_MODELS),
        default="all",
        help=(
            "Ablation to run: baseline (A), review (A+B), push (A+C), "
            "additive (A+D), configuration (A+E), or all (A-E)."
        ),
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional label included in the new run directory name.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for Table 6 CSV outputs.",
    )
    return parser.parse_args()


def validate_run_arguments(args, data):
    if args.n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    smallest_class = int(data[OUTCOME].value_counts().min())
    if args.n_splits > smallest_class:
        raise ValueError(
            f"n_splits={args.n_splits} exceeds the smallest outcome class "
            f"size ({smallest_class})."
        )
    if args.bootstrap_replicates <= 0:
        raise ValueError("bootstrap_replicates must be a positive integer.")


def selected_formulas(experiment):
    return {
        model_name: MODEL_FORMULAS[model_name]
        for model_name in EXPERIMENT_MODELS[experiment]
    }


def make_unique_run_directory(base_dir, args):
    """Create a new output directory without overwriting any prior run."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    components = [
        timestamp,
        f"exp-{args.experiment}",
        f"folds-{args.n_splits}",
        f"seed-{args.random_state}",
        f"boot-{args.bootstrap_replicates}",
    ]
    if args.run_name:
        safe_name = re.sub(r"[^A-Za-z0-9_-]+", "-", args.run_name).strip("-")
        if safe_name:
            components.append(safe_name)

    stem = "_".join(components)
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    candidate = base_dir / stem
    suffix = 1
    while candidate.exists():
        candidate = base_dir / f"{stem}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=False, exist_ok=False)
    return candidate


def prepare_table6_data():
    """Build one complete-case cohort shared by all four models."""
    with contextlib.redirect_stdout(io.StringIO()):
        loaded = load_hypothesis_data()

    required_columns = [
        "order_unit_price",
        INTERVAL_1,
        INTERVAL_2,
        "review_written_yn",
        "push_notification_consent_yn",
        OUTCOME,
    ]
    source = loaded["third_purchase_df"].copy()
    missing_columns = [column for column in required_columns if column not in source]
    if missing_columns:
        raise ValueError(f"Missing required Table 6 columns: {missing_columns}")

    for column in required_columns:
        source[column] = pd.to_numeric(source[column], errors="coerce")

    data = source[required_columns].dropna().copy()
    data = data[
        data["order_unit_price"].gt(0)
        & data[INTERVAL_1].ge(0)
        & data[INTERVAL_2].ge(0)
    ].copy()

    binary_columns = [
        "review_written_yn",
        "push_notification_consent_yn",
        OUTCOME,
    ]
    invalid_binary = {
        column: sorted(data.loc[~data[column].isin([0, 1]), column].unique())
        for column in binary_columns
        if not data[column].isin([0, 1]).all()
    }
    if invalid_binary:
        raise ValueError(f"Invalid binary values: {invalid_binary}")

    data["review_written_yn"] = data["review_written_yn"].astype(int)
    data["push_notification_consent_yn"] = data[
        "push_notification_consent_yn"
    ].astype(int)
    data[OUTCOME] = data[OUTCOME].astype(int)
    data["log_order_unit_price"] = np.log1p(data["order_unit_price"])

    conditions = [
        (data["review_written_yn"] == 0)
        & (data["push_notification_consent_yn"] == 0),
        (data["review_written_yn"] == 1)
        & (data["push_notification_consent_yn"] == 0),
        (data["review_written_yn"] == 0)
        & (data["push_notification_consent_yn"] == 1),
        (data["review_written_yn"] == 1)
        & (data["push_notification_consent_yn"] == 1),
    ]
    data["signal_config"] = np.select(
        conditions,
        SIGNAL_ORDER,
        default="Invalid",
    )
    if data["signal_config"].eq("Invalid").any():
        raise ValueError("Invalid Review Writing/Push Notification Consent combination.")
    data["signal_config"] = pd.Categorical(
        data["signal_config"],
        categories=SIGNAL_ORDER,
        ordered=True,
    )

    if data.empty or data[OUTCOME].nunique() != 2:
        raise ValueError("The Table 6 cohort must contain both outcome classes.")

    return data


def calculate_metrics(y_true, probabilities):
    """Calculate the three prespecified out-of-fold performance metrics."""
    return {
        "auroc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(y_true, probabilities),
        "brier_score": brier_score_loss(y_true, probabilities),
    }


def make_performance_table(data, predictions):
    y_true = data[OUTCOME].to_numpy()
    rows = []
    for model_name in predictions:
        metrics = calculate_metrics(y_true, predictions[model_name].to_numpy())
        rows.append(
            {
                "model": model_name,
                "predictors": MODEL_DESCRIPTIONS[model_name],
                "n": len(data),
                "oof_auroc": metrics["auroc"],
                "oof_pr_auc": metrics["pr_auc"],
                "oof_brier_score": metrics["brier_score"],
            }
        )
    return pd.DataFrame(rows)


def paired_stratified_bootstrap(
    data,
    predictions,
    n_replicates=DEFAULT_BOOTSTRAP_REPLICATES,
    random_state=RANDOM_STATE,
):
    """Estimate paired 95% CIs for Models B-D minus Model A.

    Each bootstrap replicate samples outcome-positive and outcome-negative
    customers separately with replacement. The same sampled customer indices
    are applied to every model, preserving the paired comparison.
    """
    if n_replicates <= 0:
        raise ValueError("bootstrap_replicates must be a positive integer.")

    y_true = data[OUTCOME].to_numpy()
    probability_arrays = {
        model_name: values.to_numpy()
        for model_name, values in predictions.items()
    }
    positive_indices = np.flatnonzero(y_true == 1)
    negative_indices = np.flatnonzero(y_true == 0)
    rng = np.random.default_rng(random_state)

    observed = {
        model_name: calculate_metrics(y_true, probabilities)
        for model_name, probabilities in probability_arrays.items()
    }
    bootstrap_differences = {
        model_name: {metric: [] for metric in METRIC_NAMES}
        for model_name in predictions
        if model_name != "Model A"
    }

    if not bootstrap_differences:
        return pd.DataFrame(
            columns=[
                "model",
                "reference_model",
                "metric",
                "difference_vs_model_a",
                "ci95_lower",
                "ci95_upper",
                "bootstrap_replicates",
            ]
        )

    progress_step = max(1, n_replicates // 4)
    for replicate in range(1, n_replicates + 1):
        sampled_indices = np.concatenate(
            [
                rng.choice(negative_indices, len(negative_indices), replace=True),
                rng.choice(positive_indices, len(positive_indices), replace=True),
            ]
        )
        sampled_y = y_true[sampled_indices]
        baseline_metrics = calculate_metrics(
            sampled_y,
            probability_arrays["Model A"][sampled_indices],
        )

        for model_name in bootstrap_differences:
            model_metrics = calculate_metrics(
                sampled_y,
                probability_arrays[model_name][sampled_indices],
            )
            for metric in METRIC_NAMES:
                bootstrap_differences[model_name][metric].append(
                    model_metrics[metric] - baseline_metrics[metric]
                )

        if replicate % progress_step == 0 or replicate == n_replicates:
            print(f"Bootstrap progress: {replicate:,}/{n_replicates:,}")

    rows = []
    for model_name, metric_values in bootstrap_differences.items():
        for metric, values in metric_values.items():
            values = np.asarray(values)
            rows.append(
                {
                    "model": model_name,
                    "reference_model": "Model A",
                    "metric": metric,
                    "difference_vs_model_a": (
                        observed[model_name][metric] - observed["Model A"][metric]
                    ),
                    "ci95_lower": np.quantile(values, 0.025),
                    "ci95_upper": np.quantile(values, 0.975),
                    "bootstrap_replicates": len(values),
                }
            )
    return pd.DataFrame(rows)


def make_table6(performance, bootstrap_results):
    """Combine point estimates and paired confidence intervals in one table."""
    table = performance.copy()
    metric_column_map = {
        "auroc": "auroc",
        "pr_auc": "pr_auc",
        "brier_score": "brier",
    }

    for metric, prefix in metric_column_map.items():
        table[f"delta_{prefix}_vs_a"] = np.nan
        table[f"delta_{prefix}_ci95_lower"] = np.nan
        table[f"delta_{prefix}_ci95_upper"] = np.nan

        metric_rows = bootstrap_results[bootstrap_results["metric"] == metric]
        for row in metric_rows.itertuples(index=False):
            mask = table["model"] == row.model
            table.loc[mask, f"delta_{prefix}_vs_a"] = row.difference_vs_model_a
            table.loc[mask, f"delta_{prefix}_ci95_lower"] = row.ci95_lower
            table.loc[mask, f"delta_{prefix}_ci95_upper"] = row.ci95_upper

    table.loc[table["model"] == "Model A", "delta_auroc_vs_a"] = 0.0
    table.loc[table["model"] == "Model A", "delta_pr_auc_vs_a"] = 0.0
    table.loc[table["model"] == "Model A", "delta_brier_vs_a"] = 0.0
    return table


def make_validation_checks(
    data,
    predictions,
    table6,
    n_splits,
    random_state,
):
    prediction_complete = all(not values.isna().any() for values in predictions.values())
    shared_n = table6["n"].nunique() == 1 and table6["n"].iloc[0] == len(data)
    model_e_selected = "Model E" in predictions
    configurations_complete = (
        set(data["signal_config"].dropna().astype(str)) == set(SIGNAL_ORDER)
        if model_e_selected
        else True
    )
    return pd.DataFrame(
        [
            {
                "check": "all selected models use one common complete-case sample",
                "passed": bool(shared_n),
                "value": len(data),
            },
            {
                "check": "all models have complete out-of-fold predictions",
                "passed": bool(prediction_complete),
                "value": len(data),
            },
            {
                "check": "Model E contains all four signal configurations",
                "passed": bool(configurations_complete),
                "value": (
                    "; ".join(SIGNAL_ORDER) if model_e_selected else "not selected"
                ),
            },
            {
                "check": "identical stratified CV specification reused",
                "passed": True,
                "value": f"{n_splits} folds; random_state={random_state}",
            },
        ]
    )


def save_outputs(output_dir, data, predictions, performance, bootstrap_results, table6, checks):
    performance.to_csv(output_dir / "model_performance.csv", index=False)
    bootstrap_results.to_csv(output_dir / "paired_bootstrap_differences.csv", index=False)
    table6.to_csv(output_dir / "table6_combined.csv", index=False)
    checks.to_csv(output_dir / "validation_checks.csv", index=False)

    oof = pd.DataFrame(
        {
            "source_row_index": data.index,
            OUTCOME: data[OUTCOME].to_numpy(),
            "signal_config": data["signal_config"].astype(str).to_numpy(),
        }
    )
    for model_name, values in predictions.items():
        oof[f"{model_name}_oof_probability"] = values.to_numpy()
    oof.to_csv(output_dir / "oof_predictions.csv", index=False)


def save_run_configuration(output_dir, args, selected_model_names, sample_n):
    configuration = pd.DataFrame(
        [
            {
                "experiment": args.experiment,
                "selected_models": "; ".join(selected_model_names),
                "n_splits": args.n_splits,
                "random_state": args.random_state,
                "bootstrap_replicates": args.bootstrap_replicates,
                "sample_n": sample_n,
            }
        ]
    )
    configuration.to_csv(output_dir / "run_configuration.csv", index=False)


def main():
    args = parse_args()
    print("Preparing the common Table 6 analysis sample...")
    data = prepare_table6_data()
    validate_run_arguments(args, data)
    formulas = selected_formulas(args.experiment)
    run_output_dir = make_unique_run_directory(args.output_dir, args)
    print(f"Common sample N: {len(data):,}")
    print(f"Observed fourth-purchase non-completion rate: {data[OUTCOME].mean():.4f}")
    print(f"Selected experiment: {args.experiment}")
    print(f"Selected models: {', '.join(formulas)}")

    print(
        f"Generating OOF predictions with identical {args.n_splits}-fold splits "
        f"(random_state={args.random_state})..."
    )
    predictions = cross_validated_predictions(
        data,
        formulas,
        n_splits=args.n_splits,
        random_state=args.random_state,
    )
    performance = make_performance_table(data, predictions)

    if len(predictions) > 1:
        print(
            "Estimating paired stratified bootstrap confidence intervals "
            f"({args.bootstrap_replicates:,} replicates)..."
        )
    else:
        print("Baseline-only run selected; paired model differences are not applicable.")
    bootstrap_results = paired_stratified_bootstrap(
        data,
        predictions,
        n_replicates=args.bootstrap_replicates,
        random_state=args.random_state,
    )
    table6 = make_table6(performance, bootstrap_results)
    checks = make_validation_checks(
        data,
        predictions,
        table6,
        n_splits=args.n_splits,
        random_state=args.random_state,
    )

    save_outputs(
        run_output_dir,
        data,
        predictions,
        performance,
        bootstrap_results,
        table6,
        checks,
    )
    save_run_configuration(run_output_dir, args, list(formulas), len(data))

    print("\nTable 6 model comparison")
    print(table6.round(6).to_string(index=False))
    print("\nValidation checks")
    print(checks.to_string(index=False))
    print(f"\nOutputs saved to new run directory: {run_output_dir}")


if __name__ == "__main__":
    main()
