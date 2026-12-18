"""Fixed-parameter LR comparison for Global and HVLE subgroup training."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer
from threadpoolctl import threadpool_limits

SCRIPT_DIR = Path(__file__).resolve().parent
STUDY2_DIR = SCRIPT_DIR.parent
WORKSPACE_DIR = STUDY2_DIR.parent
if str(STUDY2_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY2_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stage3_modeling_utils import (  # noqa: E402
    FEATURE_COLS,
    SOURCE_COLS,
    TEXT_COLS,
    add_brand_features,
    add_category_features,
    add_coupon_features,
    add_delivery_features,
    add_pet_calendar_features,
    add_timing_features,
    build_models,
    build_preprocessor,
    require_columns,
    split_feature_types,
)

DATA_PATH = WORKSPACE_DIR / "output" / "pet_data_clean_all_variables.csv"
OUTPUT_DIR = STUDY2_DIR / "output" / "global_vs_subgroup_survival_prediction_run_20261217"
METRICS = ("roc_auc", "pr_auc", "precision_at_20", "lift_at_20", "brier_score")
SEGMENTATION_FEATURES = [
    "order_unit_price", "review_written_yn", "push_notification_consent_yn"
]
PURCHASE_COUNT_COLS = [
    "purchased_feed_count", "purchased_snacks_count",
    "purchased_supplies_count", "purchased_essentials_count",
]
ELIGIBILITY_REQUIRED = [
    "days_to_third_purchase_from_signup", "days_from_second_to_third_purchase",
    "order_unit_price", "review_written_yn", "push_notification_consent_yn",
    "survive_yn", "pet_age_months", *PURCHASE_COUNT_COLS,
]
LR_PARAMETERS = {}
BOOTSTRAP_REPEATS = 2000


def load_eligible_data(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, low_memory=False)
    required = ["user_id", *SOURCE_COLS, *SEGMENTATION_FEATURES, *PURCHASE_COUNT_COLS]
    require_columns(raw, required, "standalone Global-versus-HVLE source data")
    if raw["user_id"].isna().any() or raw["user_id"].duplicated().any():
        raise ValueError("user_id must be present and unique.")
    numeric = sorted(
        (set(SOURCE_COLS) | set(SEGMENTATION_FEATURES) | set(PURCHASE_COUNT_COLS))
        - set(TEXT_COLS)
    )
    for column in numeric:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    for column in ("survive_yn", "review_written_yn", "push_notification_consent_yn"):
        if not raw[column].dropna().isin([0, 1]).all():
            raise ValueError(f"{column} contains values other than 0 and 1.")
    eligible = raw.loc[
        (raw["days_to_third_purchase_from_signup"] >= 0)
        & (raw["days_from_second_to_third_purchase"] >= 0)
    ].dropna(subset=ELIGIBILITY_REQUIRED).copy()
    eligible = eligible.loc[eligible["order_unit_price"] > 0].copy()
    eligible["survive_yn"] = eligible["survive_yn"].astype(int)
    eligible["noncompletion_yn"] = 1 - eligible["survive_yn"]
    add_timing_features(eligible)
    add_category_features(eligible)
    add_brand_features(eligible)
    add_coupon_features(eligible)
    add_delivery_features(eligible)
    add_pet_calendar_features(eligible)
    require_columns(eligible, FEATURE_COLS, "standalone Global-versus-HVLE features")
    return eligible[
        ["user_id", "noncompletion_yn", *SEGMENTATION_FEATURES, *FEATURE_COLS]
    ].reset_index(drop=True)


def hvle_mask(frame: pd.DataFrame, threshold: float) -> pd.Series:
    return (
        (frame["order_unit_price"] >= threshold)
        & (frame["review_written_yn"] == 0)
        & (frame["push_notification_consent_yn"] == 0)
    )


def build_subgroup_preprocessor(
    numeric: list[str], categorical: list[str], min_frequency: int
) -> ColumnTransformer:
    return ColumnTransformer([
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("power", PowerTransformer()),
            ]),
            numeric,
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=min_frequency)),
            ]),
            categorical,
        ),
    ])


def build_pipeline(
    train: pd.DataFrame,
    feature_columns: list[str],
    parameters: dict,
    args,
    model_seed: int,
    framework: str,
) -> Pipeline:
    numeric, categorical = split_feature_types(train, feature_columns)
    model = clone(build_models()["LR"])
    model.set_params(**parameters)
    model.set_params(random_state=model_seed)
    preprocessor = (
        build_subgroup_preprocessor(numeric, categorical, args.hvle_min_frequency)
        if framework == "hvle" else build_preprocessor(numeric, categorical)
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def calculate_metrics(labels, probabilities, customer_ids, top_rate: float) -> dict:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    ranking = pd.DataFrame({
        "label": labels,
        "probability": probabilities,
        "customer_id": pd.Series(customer_ids).astype("string"),
    }).sort_values(
        ["probability", "customer_id"],
        ascending=[False, True],
        kind="mergesort",
    )
    top_n = max(1, math.ceil(len(ranking) * top_rate))
    prevalence = float(ranking["label"].mean())
    precision = float(ranking.head(top_n)["label"].mean())
    return {
        "roc_auc": roc_auc_score(labels, probabilities),
        "pr_auc": average_precision_score(labels, probabilities),
        "precision_at_20": precision,
        "lift_at_20": precision / prevalence,
        "brier_score": brier_score_loss(labels, probabilities),
    }


def print_oof_bootstrap(prediction_rows: list[dict], model_specs: dict) -> None:
    predictions = pd.DataFrame(prediction_rows)
    averaged = (
        predictions.groupby(["model", "customer_id"], as_index=False)
        .agg(label=("label", "first"), probability=("probability", "mean"))
    )
    sensitivity = []
    for model in model_specs:
        current = averaged.loc[averaged["model"].eq(model)]
        sensitivity.append({
            "model": model,
            **calculate_metrics(
                current["label"], current["probability"], current["customer_id"], 0.20
            ),
        })
    print("\nOOF aggregation sensitivity (customer-averaged probabilities)")
    print(pd.DataFrame(sensitivity).round(4).to_string(index=False))

    paired = averaged.pivot(index="customer_id", columns="model", values="probability")
    labels = averaged.drop_duplicates("customer_id").set_index("customer_id")["label"]
    paired = paired.dropna().join(labels, how="inner")
    global_model, subgroup_model = list(model_specs)
    observed_global = calculate_metrics(
        paired["label"], paired[global_model], paired.index, 0.20
    )
    observed_subgroup = calculate_metrics(
        paired["label"], paired[subgroup_model], paired.index, 0.20
    )
    rng = np.random.default_rng(20261217)
    bootstrap = {metric: [] for metric in METRICS}
    for _ in range(BOOTSTRAP_REPEATS):
        sample = rng.integers(0, len(paired), len(paired))
        y = paired["label"].to_numpy()[sample]
        ids = np.arange(len(sample))
        try:
            global_metrics = calculate_metrics(
                y, paired[global_model].to_numpy()[sample], ids, 0.20
            )
            subgroup_metrics = calculate_metrics(
                y, paired[subgroup_model].to_numpy()[sample], ids, 0.20
            )
        except ValueError:
            continue
        for metric in METRICS:
            bootstrap[metric].append(subgroup_metrics[metric] - global_metrics[metric])
    rows = []
    for metric in METRICS:
        values = np.asarray(bootstrap[metric])
        rows.append({
            "metric": metric,
            "subgroup_minus_global": observed_subgroup[metric] - observed_global[metric],
            "ci_2_5": np.quantile(values, 0.025),
            "ci_97_5": np.quantile(values, 0.975),
        })
    print("\nPaired customer-level bootstrap (2,000 resamples; subgroup minus global)")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


def run() -> None:
    data = load_eligible_data(DATA_PATH)
    args = SimpleNamespace(hvle_min_frequency=10, threads=1, top_rate=0.20)
    model_specs = {"global_lr": "global", "subgroup_lr": "hvle"}
    repeat_rows: list[dict] = []
    fold_rows: list[dict] = []
    prediction_rows: list[dict] = []

    for repeat in range(1, 21):
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=41 + repeat)
        repeat_oof = {model: [] for model in model_specs}
        for fold, (train_pos, test_pos) in enumerate(
            splitter.split(np.arange(len(data)), data["noncompletion_yn"]), start=1
        ):
            fold_train = data.iloc[train_pos]
            fold_test = data.iloc[test_pos]
            threshold = float(fold_train["order_unit_price"].median())
            hvle_train = fold_train.loc[hvle_mask(fold_train, threshold)]
            hvle_test = fold_test.loc[hvle_mask(fold_test, threshold)]
            for model, framework in model_specs.items():
                if framework == "global":
                    train, test = fold_train, hvle_test
                else:
                    train, test = hvle_train, hvle_test
                pipeline = build_pipeline(
                    train, FEATURE_COLS, LR_PARAMETERS, args,
                    model_seed=41 + repeat, framework=framework,
                )
                with threadpool_limits(limits=1):
                    pipeline.fit(train[FEATURE_COLS], train["noncompletion_yn"])
                    probability = pipeline.predict_proba(test[FEATURE_COLS])[:, 1]
                metrics = calculate_metrics(
                    test["noncompletion_yn"], probability, test["user_id"], 0.20
                )
                fold_rows.append({
                    "repeat": repeat, "fold": fold, "model": model,
                    "training_samples": len(train), "evaluated_n": len(test),
                    "features": len(FEATURE_COLS), **metrics,
                })
                repeat_oof[model].extend(
                    zip(test["noncompletion_yn"], probability, test["user_id"])
                )
                prediction_rows.extend(
                    {
                        "repeat": repeat,
                        "model": model,
                        "customer_id": customer_id,
                        "label": int(label),
                        "probability": float(score),
                    }
                    for label, score, customer_id in zip(
                        test["noncompletion_yn"], probability, test["user_id"]
                    )
                )
        for model, values in repeat_oof.items():
            labels, probabilities, customer_ids = zip(*values)
            repeat_rows.append({
                "repeat": repeat, "model": model, "evaluated_n": len(values),
                **calculate_metrics(labels, probabilities, customer_ids, 0.20),
            })

    fold_results = pd.DataFrame(fold_rows)
    repeat_metrics = pd.DataFrame(repeat_rows)
    summary_rows = []
    for model, group in repeat_metrics.groupby("model", sort=False):
        model_folds = fold_results.loc[fold_results["model"].eq(model)]
        row = {
            "model": model, "repeats": len(group), "features": len(FEATURE_COLS),
            "training_samples_mean": model_folds["training_samples"].mean(),
            "evaluated_n_mean": group["evaluated_n"].mean(),
        }
        for metric in METRICS:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_sd"] = group[metric].std(ddof=1)
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    print_oof_bootstrap(prediction_rows, model_specs)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fold_results.to_csv(OUTPUT_DIR / "fold_results.csv", index=False, float_format="%.4f")
    summary.to_csv(OUTPUT_DIR / "summary.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    run()
