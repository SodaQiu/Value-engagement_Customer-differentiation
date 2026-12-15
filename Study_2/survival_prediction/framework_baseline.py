"""Tune and evaluate four logistic-regression framework baselines.

Stage 1 keeps the original single-seed cross-validation grid search. Stage 2
selects one candidate per framework and evaluates it with repeated stratified
cross-validation. The two stages are saved separately so tuning results are
not confused with final repeated-CV performance estimates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_CODE = Path(__file__).resolve().parent / "survival_prediction"
if str(ORIGINAL_CODE) not in sys.path:
    sys.path.insert(0, str(ORIGINAL_CODE))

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


CUSTOMER_ID = "user_id"
TARGET = "noncompletion_yn"
SEGMENTATION_FEATURES = [
    "order_unit_price",
    "review_written_yn",
    "push_notification_consent_yn",
]
INFORMATION_MATCHED_FEATURES = [*FEATURE_COLS, *SEGMENTATION_FEATURES]
PURCHASE_COUNT_COLS = [
    "purchased_feed_count",
    "purchased_snacks_count",
    "purchased_supplies_count",
    "purchased_essentials_count",
]
ELIGIBILITY_REQUIRED = [
    "days_to_third_purchase_from_signup",
    "days_from_second_to_third_purchase",
    "order_unit_price",
    "review_written_yn",
    "push_notification_consent_yn",
    "survive_yn",
    "pet_age_months",
    *PURCHASE_COUNT_COLS,
]
FRAMEWORKS = ("global", "random_subset", "hvle", "information_matched")
METRICS = ("roc_auc", "pr_auc", "precision_at_20", "lift_at_20", "brier_score")


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:d}h {minutes:02d}m {seconds:02d}s"
    if minutes:
        return f"{minutes:d}m {seconds:02d}s"
    return f"{seconds:d}s"


def print_progress(stage: str, completed: int, total: int, started: float, detail: str) -> None:
    elapsed = time.perf_counter() - started
    rate = completed / elapsed if elapsed > 0 else 0.0
    remaining = (total - completed) / rate if rate > 0 else float("nan")
    eta = format_duration(remaining) if math.isfinite(remaining) else "unknown"
    print(
        f"[{stage}] {completed}/{total} ({completed / total:.1%}) | "
        f"elapsed {format_duration(elapsed)} | ETA {eta} | {detail}",
        flush=True,
    )


def add_original_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    add_timing_features(result)
    add_category_features(result)
    add_brand_features(result)
    add_coupon_features(result)
    add_delivery_features(result)
    add_pet_calendar_features(result)
    require_columns(result, FEATURE_COLS, "framework baseline features")
    return result


def load_eligible_data(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, low_memory=False)
    required = [
        CUSTOMER_ID,
        *SOURCE_COLS,
        *SEGMENTATION_FEATURES,
        *PURCHASE_COUNT_COLS,
    ]
    require_columns(raw, required, "framework baseline source data")
    raw = raw.copy()
    raw["source_row"] = raw.index.astype(int)

    if raw[CUSTOMER_ID].isna().any() or raw[CUSTOMER_ID].duplicated().any():
        raise ValueError("user_id must be present and unique.")

    numeric = sorted(
        (set(SOURCE_COLS) | set(SEGMENTATION_FEATURES) | set(PURCHASE_COUNT_COLS))
        - set(TEXT_COLS)
    )
    for column in numeric:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")

    for column in ("survive_yn", "review_written_yn", "push_notification_consent_yn"):
        values = raw[column].dropna()
        if not values.isin([0, 1]).all():
            raise ValueError(f"{column} contains values other than 0 and 1.")

    eligible = raw.loc[
        (raw["days_to_third_purchase_from_signup"] >= 0)
        & (raw["days_from_second_to_third_purchase"] >= 0)
    ].copy()
    eligible = eligible.dropna(subset=ELIGIBILITY_REQUIRED)
    eligible = eligible.loc[eligible["order_unit_price"] > 0].copy()
    eligible["survive_yn"] = eligible["survive_yn"].astype(int)
    eligible[TARGET] = 1 - eligible["survive_yn"]
    eligible = add_original_features(eligible)

    columns = [
        CUSTOMER_ID,
        "source_row",
        TARGET,
        "survive_yn",
        *SEGMENTATION_FEATURES,
        *FEATURE_COLS,
    ]
    result = eligible[columns].reset_index(drop=True)
    if result[TARGET].nunique() != 2:
        raise ValueError("Eligible data must contain both target classes.")
    return result


def hvle_mask(frame: pd.DataFrame, threshold: float) -> pd.Series:
    return (
        (frame["order_unit_price"] >= threshold)
        & (frame["review_written_yn"] == 0)
        & (frame["push_notification_consent_yn"] == 0)
    )


def random_subset(
    train_positions: np.ndarray,
    size: int,
    subset_seed: int,
    fold: int,
) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([subset_seed, fold]))
    selected = rng.choice(np.asarray(train_positions), size=size, replace=False)
    return np.sort(selected)


def grid_candidates(args: argparse.Namespace) -> list[dict]:
    common = {
        "C": args.c,
        "class_weight": args.class_weight,
    }
    candidates = []
    for values in ParameterGrid(common):
        candidates.append({**values, "penalty": "l1", "solver": "liblinear", "l1_ratio": None})
        candidates.append({**values, "penalty": "l2", "solver": "lbfgs", "l1_ratio": None})
        for ratio in args.l1_ratio:
            candidates.append(
                {
                    **values,
                    "penalty": "elasticnet",
                    "solver": "saga",
                    "l1_ratio": ratio,
                }
            )

    fixed = {
        "max_iter": args.max_iter,
        "tol": args.tol,
        "fit_intercept": args.fit_intercept,
        "intercept_scaling": args.intercept_scaling,
        "dual": False,
        "warm_start": False,
    }
    return [{**candidate, **fixed} for candidate in candidates]


def candidate_id(parameters: dict) -> str:
    payload = json.dumps(parameters, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def build_pipeline(
    train: pd.DataFrame,
    feature_columns: list[str],
    parameters: dict,
    args,
    model_seed: int,
):
    numeric, categorical = split_feature_types(train, feature_columns)
    model = clone(build_models()["LR"])
    model.set_params(**parameters)
    available = model.get_params(deep=False)
    if "random_state" in available:
        model.set_params(random_state=model_seed)
    if "n_jobs" in available:
        model.set_params(n_jobs=args.threads)
    return Pipeline(
        [
            ("preprocessor", build_preprocessor(numeric, categorical)),
            ("model", model),
        ]
    )


def calculate_metrics(labels, probabilities, customer_ids, top_rate: float) -> dict:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    ranking = pd.DataFrame(
        {
            "label": labels,
            "probability": probabilities,
            "customer_id": pd.Series(customer_ids).astype("string"),
        }
    ).sort_values(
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


def training_spec(
    framework: str,
    train_positions: np.ndarray,
    hvle_train_positions: np.ndarray,
    args: argparse.Namespace,
    fold: int,
    subset_seed: int,
):
    features = INFORMATION_MATCHED_FEATURES if framework == "information_matched" else FEATURE_COLS
    if framework in {"global", "information_matched"}:
        positions = train_positions
    elif framework == "hvle":
        positions = hvle_train_positions
    else:
        positions = random_subset(train_positions, len(hvle_train_positions), subset_seed, fold)
    return np.asarray(positions), list(features)


def evaluate_candidate(
    eligible: pd.DataFrame,
    framework: str,
    parameters: dict,
    args: argparse.Namespace,
    evaluation_seed: int | None = None,
    subset_seed: int | None = None,
) -> tuple[dict, list[dict]]:
    evaluation_seed = args.seed if evaluation_seed is None else evaluation_seed
    subset_seed = args.subset_seed if subset_seed is None else subset_seed
    splitter = StratifiedKFold(
        n_splits=args.folds,
        shuffle=True,
        random_state=evaluation_seed,
    )
    fold_rows = []
    oof_rows = []

    for fold, (train_positions, test_positions) in enumerate(
        splitter.split(np.arange(len(eligible)), eligible[TARGET]),
        start=1,
    ):
        fold_train = eligible.iloc[train_positions]
        fold_test = eligible.iloc[test_positions]
        threshold = float(fold_train["order_unit_price"].median())
        train_hvle_local = np.flatnonzero(hvle_mask(fold_train, threshold).to_numpy())
        hvle_train_positions = np.asarray(train_positions)[train_hvle_local]
        hvle_test = fold_test.loc[hvle_mask(fold_test, threshold)].copy()
        if len(hvle_train_positions) == 0 or hvle_test.empty:
            raise ValueError(f"Empty HVLE train/test population in fold {fold}.")

        selected_positions, features = training_spec(
            framework,
            np.asarray(train_positions),
            hvle_train_positions,
            args,
            fold,
            subset_seed,
        )
        train = eligible.iloc[selected_positions]
        pipeline = build_pipeline(train, features, parameters, args, evaluation_seed)
        with threadpool_limits(limits=args.threads):
            pipeline.fit(train[features], train[TARGET])
            probability = pipeline.predict_proba(hvle_test[features])[:, 1]

        fold_metrics = calculate_metrics(
            hvle_test[TARGET], probability, hvle_test[CUSTOMER_ID], args.top_rate
        )
        fold_rows.append(
            {
                "fold": fold,
                "training_samples": len(train),
                "features": len(features),
                **fold_metrics,
            }
        )
        for customer_id, label, score in zip(
            hvle_test[CUSTOMER_ID], hvle_test[TARGET], probability
        ):
            oof_rows.append(
                {
                    "customer_id": customer_id,
                    "label": int(label),
                    "probability": float(score),
                }
            )

    folds = pd.DataFrame(fold_rows)
    oof = pd.DataFrame(oof_rows)
    pooled = calculate_metrics(oof["label"], oof["probability"], oof["customer_id"], args.top_rate)
    summary = {
        "framework": framework,
        "candidate_id": candidate_id(parameters),
        "parameters_json": json.dumps(parameters, sort_keys=True),
        "training_samples_mean": float(folds["training_samples"].mean()),
        "evaluated_n": int(len(oof)),
        "features": int(folds["features"].iloc[0]),
    }
    for metric in METRICS:
        summary[f"fold_{metric}_mean"] = float(folds[metric].mean())
        summary[f"fold_{metric}_sd"] = float(folds[metric].std(ddof=1))
        summary[f"pooled_{metric}"] = float(pooled[metric])
    return summary, fold_rows


def run_grid_search(eligible: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    candidates = grid_candidates(args)
    total = len(FRAMEWORKS) * len(candidates)
    started = time.perf_counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"[Grid] Starting {len(FRAMEWORKS)} frameworks x {len(candidates)} candidates "
        f"x {args.folds} folds = {total * args.folds} model fits.",
        flush=True,
    )
    for framework in FRAMEWORKS:
        print(f"[Grid] Framework: {framework}", flush=True)
        for parameters in candidates:
            summary, _ = evaluate_candidate(eligible, framework, parameters, args)
            rows.append(summary)
            completed = len(rows)
            if completed % args.progress_every == 0 or completed == total:
                print_progress(
                    "Grid",
                    completed,
                    total,
                    started,
                    f"{framework} / {summary['candidate_id']}",
                )
            if completed % args.checkpoint_every == 0 or completed == total:
                pd.DataFrame(rows).to_csv(
                    args.output,
                    index=False,
                    float_format="%.10g",
                )
    results = pd.DataFrame(rows)
    results.to_csv(args.output, index=False, float_format="%.10g")
    print(f"[Grid] Saved {len(results)} candidate records to {args.output}", flush=True)
    return results


def select_candidates(grid_results: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    selection_column = f"pooled_{args.selection_metric}"
    if selection_column not in grid_results.columns:
        raise ValueError(f"Selection column not found in grid results: {selection_column}")

    selected = []
    ascending = args.selection_metric == "brier_score"
    for framework in FRAMEWORKS:
        framework_rows = grid_results.loc[grid_results["framework"] == framework].copy()
        if framework_rows.empty:
            raise ValueError(f"No grid-search rows found for framework: {framework}")
        framework_rows[selection_column] = pd.to_numeric(
            framework_rows[selection_column],
            errors="raise",
        )
        best = framework_rows.sort_values(
            [selection_column, "candidate_id"],
            ascending=[ascending, True],
            kind="mergesort",
        ).iloc[0]
        selected.append(best)

    selected_df = pd.DataFrame(selected).reset_index(drop=True)
    selected_df.insert(2, "selection_metric", args.selection_metric)
    selected_df.insert(3, "selection_value", selected_df[selection_column].astype(float))
    args.selected_output.parent.mkdir(parents=True, exist_ok=True)
    selected_df.to_csv(args.selected_output, index=False, float_format="%.10g")
    print(f"[Selection] Selected one candidate per framework using {selection_column}:", flush=True)
    for row in selected_df.itertuples(index=False):
        print(
            f"  - {row.framework}: {row.candidate_id} "
            f"({selection_column}={getattr(row, selection_column):.4f})",
            flush=True,
        )
    print(f"[Selection] Saved to {args.selected_output}", flush=True)
    return selected_df


def summarize_repeated_results(repeated: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for framework, group in repeated.groupby("framework", sort=False):
        first = group.iloc[0]
        row = {
            "framework": framework,
            "candidate_id": first["candidate_id"],
            "parameters_json": first["parameters_json"],
            "repeats": int(len(group)),
            "training_samples_mean": float(group["training_samples_mean"].mean()),
            "evaluated_n_mean": float(group["evaluated_n"].mean()),
            "features": int(first["features"]),
        }
        for metric in METRICS:
            values = pd.to_numeric(group[f"pooled_{metric}"], errors="raise")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
            row[f"{metric}_p2_5"] = float(values.quantile(0.025))
            row[f"{metric}_p97_5"] = float(values.quantile(0.975))
        rows.append(row)
    return pd.DataFrame(rows)


def make_table13_results(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Return the compact final-results table used for Table 13."""
    columns = [
        "framework",
        "roc_auc_mean",
        "pr_auc_mean",
        "precision_at_20_mean",
        "lift_at_20_mean",
        "brier_score_mean",
    ]
    return summary_df[columns].copy()


def run_repeated_evaluation(
    eligible: pd.DataFrame,
    selected: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    total = len(selected) * args.repeats
    started = time.perf_counter()
    args.repeated_metrics_output.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"[Repeated CV] Starting {len(selected)} selected candidates x {args.repeats} repeats "
        f"x {args.folds} folds = {total * args.folds} model fits.",
        flush=True,
    )

    for selected_row in selected.itertuples(index=False):
        parameters = json.loads(selected_row.parameters_json)
        print(
            f"[Repeated CV] Framework: {selected_row.framework}; "
            f"candidate: {selected_row.candidate_id}",
            flush=True,
        )
        for repeat in range(1, args.repeats + 1):
            evaluation_seed = args.seed + repeat - 1
            subset_seed = args.subset_seed + repeat - 1
            summary, _ = evaluate_candidate(
                eligible,
                selected_row.framework,
                parameters,
                args,
                evaluation_seed=evaluation_seed,
                subset_seed=subset_seed,
            )
            rows.append(
                {
                    "repeat": repeat,
                    "evaluation_seed": evaluation_seed,
                    "subset_seed": subset_seed,
                    **summary,
                }
            )
            completed = len(rows)
            repeated_df = pd.DataFrame(rows)
            repeated_df.to_csv(
                args.repeated_metrics_output,
                index=False,
                float_format="%.10g",
            )
            print_progress(
                "Repeated CV",
                completed,
                total,
                started,
                f"{selected_row.framework} / repeat {repeat}/{args.repeats} / seed {evaluation_seed}",
            )

    repeated_df = pd.DataFrame(rows)
    summary_df = summarize_repeated_results(repeated_df)
    summary_df.to_csv(args.repeated_summary_output, index=False, float_format="%.10g")
    table13_df = make_table13_results(summary_df)
    table13_df.to_csv(args.table13_output, index=False, float_format="%.10g")
    print(f"[Repeated CV] Saved repeat metrics to {args.repeated_metrics_output}", flush=True)
    print(f"[Repeated CV] Saved summary to {args.repeated_summary_output}", flush=True)
    print(f"[Repeated CV] Saved compact Table 13 results to {args.table13_output}", flush=True)
    return repeated_df, summary_df


def run(args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    eligible = load_eligible_data(args.data)
    print(f"Loaded {len(eligible):,} eligible customers from {args.data}", flush=True)

    if args.reuse_grid:
        if not args.output.exists():
            raise FileNotFoundError(f"Cannot reuse missing grid results: {args.output}")
        grid_results = pd.read_csv(args.output)
        print(
            f"[Grid] Reusing {len(grid_results)} existing candidate records from {args.output}",
            flush=True,
        )
    else:
        grid_results = run_grid_search(eligible, args)

    selected = select_candidates(grid_results, args)
    repeated, repeated_summary = run_repeated_evaluation(eligible, selected, args)
    return {
        "grid_results": grid_results,
        "selected_candidates": selected,
        "repeated_metrics": repeated,
        "repeated_summary": repeated_summary,
    }


def parse_class_weight(value: str):
    return None if value.lower() == "none" else value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data" / "pet_data_clean_all_variables.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "output" / "framework_baseline_grid_candidates.csv",
    )
    parser.add_argument("--c", nargs="+", type=float, default=[0.001, 0.01, 0.03, 0.1, 0.3, 0.5, 1, 3, 10, 100])
    parser.add_argument("--class-weight", nargs="+", type=parse_class_weight, default=[None, "balanced"])
    parser.add_argument("--l1-ratio", nargs="+", type=float, default=[0.1, 0.3, 0.5, 0.7, 0.9])
    parser.add_argument("--max-iter", type=int, default=10000)
    parser.add_argument("--tol", type=float, default=0.0001)
    parser.add_argument("--fit-intercept", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--intercept-scaling", type=float, default=1.0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subset-seed", type=int, default=101)
    parser.add_argument("--top-rate", type=float, default=0.20)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--repeats",
        type=int,
        default=20,
        help="Repeated-CV runs for the selected candidate in each framework.",
    )
    parser.add_argument(
        "--selection-metric",
        choices=METRICS,
        default="roc_auc",
        help="Pooled grid-search metric used to select one candidate per framework.",
    )
    parser.add_argument(
        "--reuse-grid",
        action="store_true",
        help="Reuse --output instead of rerunning the single-seed grid search.",
    )
    parser.add_argument("--progress-every", type=int, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--selected-output", type=Path)
    parser.add_argument("--repeated-metrics-output", type=Path)
    parser.add_argument("--repeated-summary-output", type=Path)
    parser.add_argument("--table13-output", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.folds < 2:
        raise ValueError("--folds must be at least 2.")
    if not 0 < args.top_rate <= 1:
        raise ValueError("--top-rate must be in (0, 1].")
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1.")
    if args.progress_every < 1 or args.checkpoint_every < 1:
        raise ValueError("Progress and checkpoint intervals must be at least 1.")

    output_stem = args.output.stem
    output_dir = args.output.parent
    if args.selected_output is None:
        args.selected_output = output_dir / f"{output_stem}_selected_candidates.csv"
    if args.repeated_metrics_output is None:
        args.repeated_metrics_output = output_dir / f"{output_stem}_repeated_metrics.csv"
    if args.repeated_summary_output is None:
        args.repeated_summary_output = output_dir / f"{output_stem}_repeated_summary.csv"
    if args.table13_output is None:
        args.table13_output = output_dir / "table13_final_results.csv"
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
