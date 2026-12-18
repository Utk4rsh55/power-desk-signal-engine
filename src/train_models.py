"""Feature exclusions, chronological split helpers, and training CLI wrapper.

This module holds the canonical target/feature exclusions (`TARGET_COL`, `TIME_COL`,
`NON_FEATURE_COLS`), the four expanding validation fold definitions (`validation_folds`),
and delivery-day chronological splitting (`get_chronological_splits`).
Actual LightGBM training and ablation live in `src.experiments`; run
`python -m src.train_models --run` to execute the active training study.
"""
import argparse
import json

import pandas as pd

TARGET_COL = "mcp_rs_mwh"
TIME_COL = "timestamp_ist"

NON_FEATURE_COLS = {
    TIME_COL,
    TARGET_COL,
    "forecast_origin_ist",
    "latest_obs_ist",
    "date",
    "source_file",
    "granularity",
    "season_india",
    "tod_bucket",
    "year",
}


def validation_folds():
    """Preserve the four original 180-day evaluations and 122-day gap."""
    folds = []
    start = pd.Timestamp("2018-01-09")
    for i in range(4):
        first = pd.Timestamp("2021-09-12") + pd.Timedelta(days=180*i)
        last = first + pd.Timedelta(days=179)
        train_end = first - pd.Timedelta(days=123)
        folds.append(dict(fold=i+1, inner_train_range=f"{start:%Y-%m-%d} -> {train_end:%Y-%m-%d}",
                          eval_range=f"{first:%Y-%m-%d} -> {last:%Y-%m-%d}",
                          n_train_rows=24*((train_end-start).days+1), n_eval_rows=180*24))
    return folds


def get_chronological_splits(
    df: pd.DataFrame,
    train_frac: float = 0.75,
    val_frac: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split time-ordered DataFrame strictly by complete delivery-day groups."""
    ordered = df.sort_values(TIME_COL).reset_index(drop=True)
    unique_days = sorted(ordered["date"].unique().tolist())
    n_days = len(unique_days)
    train_day_end = int(n_days * train_frac)
    val_day_end = train_day_end + int(n_days * val_frac)

    train_days = set(unique_days[:train_day_end])
    val_days = set(unique_days[train_day_end:val_day_end])
    test_days = set(unique_days[val_day_end:])

    train_df = ordered[ordered["date"].isin(train_days)].copy().reset_index(drop=True)
    val_df = ordered[ordered["date"].isin(val_days)].copy().reset_index(drop=True)
    test_df = ordered[ordered["date"].isin(test_days)].copy().reset_index(drop=True)

    assert train_df[TIME_COL].max() < val_df[TIME_COL].min(), "Train/Val overlap!"
    assert val_df[TIME_COL].max() < test_df[TIME_COL].min(), "Val/Test overlap!"
    assert not (train_days & val_days) and not (val_days & test_days), "Date overlap!"
    return train_df, val_df, test_df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="store_true",
        help="Execute the LightGBM feature-ablation and refit pipeline (src.experiments).",
    )
    args = parser.parse_args()
    if args.run:
        from src.experiments import ablate, evaluate_study

        evaluate_study(ablate())
    else:
        print(
            "Configured expanding validation folds (actual training lives in src.experiments):\n"
            + json.dumps(validation_folds(), indent=2)
            + "\nRun `python -m src.train_models --run` or `python -m src.experiments` to train."
        )


if __name__ == "__main__":
    main()
