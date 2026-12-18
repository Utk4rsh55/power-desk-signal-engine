"""Automated verification and adversarial post-cutoff leakage tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.build_features import build_features_from_frame  # noqa: E402
from src.train_models import NON_FEATURE_COLS, get_chronological_splits  # noqa: E402

FEATURES_PATH = ROOT_DIR / "data" / "processed" / "market_features.parquet"
HOURLY_PATH = ROOT_DIR / "data" / "processed" / "market_hourly.parquet"

FORBIDDEN_LEAKY_COLS = {
    "purchase_bid_mw",
    "sell_bid_mw",
    "mcv_mw",
    "final_scheduled_vol_mw",
    "weighted_mcp_rs_mwh",
    "bid_ratio",
    "net_demand_surplus_mw",
    "clearing_rate",
    "news_volume",
    "news_sentiment_mean",
    "news_sentiment_min",
    "news_sentiment_max",
    "has_news",
    "temp_mean_5cities",
    "temp_max_5cities",
    "cdd_5cities",
    "hdd_5cities",
    "humidity_mean_5cities",
    "wind_mean_5cities",
    "solar_mean_5cities",
    "delhi_temperature_2m",
    "mumbai_temperature_2m",
}


def test_market_features_zero_nans_and_complete_days() -> None:
    assert FEATURES_PATH.exists(), f"Missing {FEATURES_PATH}"
    df = pd.read_parquet(FEATURES_PATH)
    assert len(df) > 0
    assert int(df.isna().sum().sum()) == 0, "market_features.parquet contains NaNs"
    assert str(df["timestamp_ist"].dt.tz) == "Asia/Kolkata"
    assert df["timestamp_ist"].is_monotonic_increasing
    assert int(df["timestamp_ist"].duplicated().sum()) == 0
    assert set(df["granularity"].unique()).issubset({"15min_to_hourly", "hourly"})

    day_counts = df.groupby("date")["hour"].count()
    assert (day_counts == 24).all(), "Incomplete delivery days detected!"


def test_strict_forecast_origin_and_no_post_cutoff_leakage() -> None:
    df = pd.read_parquet(FEATURES_PATH)
    leaked = FORBIDDEN_LEAKY_COLS & set(df.columns)
    assert not leaked, f"Found contemporaneous leaky columns: {sorted(leaked)}"

    lag24_cols = [c for c in df.columns if c.endswith("_lag_24h")]
    assert not lag24_cols, f"Unsafe 24h lag columns still present: {lag24_cols}"

    # Verify every delivery day shares a single (D-1) 11:00 IST forecast cutoff
    assert (df["latest_obs_ist"] < df["forecast_origin_ist"]).all()
    assert (df["forecast_origin_ist"].dt.hour == 11).all()
    assert (df["latest_obs_ist"].dt.hour == 10).all()

    raw = pd.read_parquet(HOURLY_PATH)
    raw_lookup = raw.set_index("timestamp_ist")

    # Inspect all 24 hours of a sample delivery day
    sample_day = df["date"].iloc[len(df) // 2]
    day_df = df[df["date"] == sample_day]
    assert len(day_df) == 24
    assert day_df["forecast_origin_ist"].nunique() == 1
    assert day_df["latest_obs_ist"].nunique() == 1

    cutoff = day_df["forecast_origin_ist"].iloc[0]
    origin_obs = day_df["latest_obs_ist"].iloc[0]
    for _, row in day_df.iterrows():
        ts = row["timestamp_ist"]
        h = int(row["hour"])
        # Confirm same-hour latest-known MCP comes strictly from before cutoff
        expected_src_ts = ts - pd.Timedelta(hours=24 if h <= 10 else 48)
        assert expected_src_ts < cutoff
        assert np.isclose(
            row["mcp_same_hour_latest_known"], raw_lookup.loc[expected_src_ts, "mcp_rs_mwh"]
        )
        assert np.isclose(
            row["mcp_lag_48h"], raw_lookup.loc[ts - pd.Timedelta(hours=48), "mcp_rs_mwh"]
        )
        assert np.isclose(
            row["temp_mean_5cities_lag_48h"],
            raw_lookup.loc[ts - pd.Timedelta(hours=48), "temp_mean_5cities"],
        )
        assert np.isclose(
            row["mcp_at_origin"], raw_lookup.loc[origin_obs, "mcp_rs_mwh"]
        )


def test_deliberate_post_cutoff_perturbation_invariance() -> None:
    """Adversarial test: corrupting ALL data >= (D-1) 11:00 IST must NOT alter day D features."""
    raw = pd.read_parquet(HOURLY_PATH)
    raw_18_24 = raw[
        (raw["timestamp_ist"] >= "2024-05-01 00:00:00+05:30")
        & (raw["timestamp_ist"] <= "2024-05-25 23:00:00+05:30")
    ].copy()

    target_day_str = "2024-05-24"
    cutoff_ts = pd.Timestamp("2024-05-23 11:00:00+05:30")

    clean_feats = build_features_from_frame(raw_18_24)
    clean_day = clean_feats[clean_feats["date"] == target_day_str].reset_index(drop=True)
    assert len(clean_day) == 24

    # Corrupt EVERY market, weather, and news observation at or after (D-1) 11:00 IST
    corrupted = raw_18_24.copy()
    post_mask = corrupted["timestamp_ist"] >= cutoff_ts
    corrupt_cols = [
        "mcp_rs_mwh",
        "purchase_bid_mw",
        "sell_bid_mw",
        "mcv_mw",
        "final_scheduled_vol_mw",
        "weighted_mcp_rs_mwh",
        "bid_ratio",
        "net_demand_surplus_mw",
        "clearing_rate",
        "temp_mean_5cities",
        "temp_max_5cities",
        "humidity_mean_5cities",
        "wind_mean_5cities",
        "solar_mean_5cities",
        "delhi_temperature_2m",
        "mumbai_temperature_2m",
        "delhi_precipitation",
        "news_volume",
        "news_sentiment_mean",
    ]
    for col in corrupt_cols:
        if col in corrupted.columns:
            corrupted.loc[post_mask, col] = 99999.0

    corrupt_feats = build_features_from_frame(corrupted)
    corrupt_day = corrupt_feats[corrupt_feats["date"] == target_day_str].reset_index(drop=True)
    assert len(corrupt_day) == 24

    feature_cols = [
        c
        for c in clean_day.columns
        if c not in NON_FEATURE_COLS and pd.api.types.is_numeric_dtype(clean_day[c])
    ]
    for col in feature_cols:
        assert np.allclose(clean_day[col].to_numpy(), corrupt_day[col].to_numpy()), (
            f"LEAKAGE DETECTED in feature '{col}' after post-cutoff perturbation!"
        )


def test_complete_delivery_day_splits() -> None:
    df = pd.read_parquet(FEATURES_PATH)
    train_df, val_df, test_df = get_chronological_splits(df)

    for split_name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        counts = part.groupby("date")["hour"].count()
        assert (counts == 24).all(), f"{split_name} split contains partial delivery days!"

    assert not (set(train_df["date"]) & set(val_df["date"]))
    assert not (set(val_df["date"]) & set(test_df["date"]))
