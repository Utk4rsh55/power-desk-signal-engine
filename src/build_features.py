"""Feature engineering pipeline for the Power Desk Signal Engine.

Reads data/processed/market_hourly.parquet (genuine sub-hourly/hourly IEX DAM
observations only) and builds a strictly causal day-ahead feature table saved to
data/processed/market_features.parquet.

Strict Day-Ahead Forecast Origin Discipline:
- Every delivery day D (00:00..23:00 IST) shares a single forecast cutoff:
    forecast_origin_ist(D) = (D - 1 day) 11:00:00+05:30
  (historical experiment convention, not a claim about exchange gate closure).
- Latest allowed hourly observation:
    latest_obs_ist(D) = (D - 1 day) 10:00:00+05:30  (< forecast_origin_ist(D)).
- Latest allowed daily news aggregate:
    date <= D - 2 days (since day D-1 news aggregates span up to 23:59 IST).
- All 24 hourly rows for delivery day D use ONLY observations strictly before
  forecast_origin_ist(D):
    1) Origin-anchored snapshots & rolling windows ending at (D-1) 10:00 IST.
    2) Uniform same-hour-of-day diurnal lags >= 48h (t-48h, t-72h, t-168h, t-336h)
       plus `mcp_same_hour_latest_known` (t-24h for h<=10, t-48h for h>=11).
    3) Exclude unqualified 24h lags under the delivery-hour convention.
       Already published DAM prices are a separate availability scenario.
- Preserves complete 24-hour delivery days only.
"""

from __future__ import annotations

import logging
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("build_features")

IST_TZ = "Asia/Kolkata"
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
INPUT_PARQUET = WORKSPACE_ROOT / "data" / "processed" / "market_hourly.parquet"
OUTPUT_PARQUET = WORKSPACE_ROOT / "data" / "processed" / "market_features.parquet"

CITIES = ["delhi", "mumbai", "ahmedabad", "chennai", "kolkata"]
WEATHER_METRICS = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "shortwave_radiation",
    "precipitation",
]

LEAKY_CONTEMPORANEOUS_COLS = (
    [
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
    ]
    + [f"{c}_{m}" for c in CITIES for m in WEATHER_METRICS]
)


def _reindex_hourly_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Place observations onto a gap-free 1-hour IST grid before lagging."""
    work = df.copy()
    work["timestamp_ist"] = pd.to_datetime(work["timestamp_ist"])
    if getattr(work["timestamp_ist"].dt, "tz", None) is None:
        work["timestamp_ist"] = work["timestamp_ist"].dt.tz_localize(IST_TZ)
    else:
        work["timestamp_ist"] = work["timestamp_ist"].dt.tz_convert(IST_TZ)

    work = work.sort_values("timestamp_ist").drop_duplicates("timestamp_ist", keep="last")
    full_idx = pd.date_range(
        start=work["timestamp_ist"].min(),
        end=work["timestamp_ist"].max(),
        freq="1h",
        tz=IST_TZ,
    )
    work["_has_obs"] = True
    grid = work.set_index("timestamp_ist").reindex(full_idx)
    grid.index.name = "timestamp_ist"
    grid["_has_obs"] = grid["_has_obs"].fillna(False).astype(bool)
    return grid.reset_index()


def _lookup_at_origin(series_by_ts: pd.Series, origin_obs_ts: pd.Series) -> np.ndarray:
    """Lookup values at exact latest_obs_ist = (D - 1) 10:00 IST for every row."""
    return series_by_ts.reindex(origin_obs_ts).to_numpy()


def add_origin_safe_features(grid_df: pd.DataFrame) -> pd.DataFrame:
    """Engineer strictly pre-cutoff ((D-1) 11:00 IST) market, weather, and news features."""
    df = grid_df.copy()
    ts = df["timestamp_ist"]
    delivery_day = ts.dt.floor("D")

    # Forecast origin is (D-1) 11:00 IST; latest complete hourly obs is (D-1) 10:00 IST
    forecast_origin_ts = delivery_day - pd.Timedelta(hours=13)
    latest_obs_ts = delivery_day - pd.Timedelta(hours=14)
    hours_of_day = ts.dt.hour

    new_cols: dict[str, pd.Series | np.ndarray] = {
        "forecast_origin_ist": forecast_origin_ts,
        "latest_obs_ist": latest_obs_ts,
    }

    # --- 1. Price & Market Features (strictly <= (D-1) 10:00 IST) ---
    mcp = df["mcp_rs_mwh"]
    mcp_indexed = df.set_index("timestamp_ist")["mcp_rs_mwh"]

    # Uniform same-hour lags >= 48h (guaranteed <= (D-2) 23:00 < (D-1) 11:00)
    for h in (48, 72, 96, 168, 336):
        new_cols[f"mcp_lag_{h}h"] = mcp.shift(h)

    # Latest known same-hour MCP strictly <= (D-1) 10:00 (t-24h if h<=10 else t-48h)
    mcp_24 = mcp.shift(24)
    mcp_48 = new_cols["mcp_lag_48h"]
    new_cols["mcp_same_hour_latest_known"] = np.where(hours_of_day <= 10, mcp_24, mcp_48)

    # Same-hour multi-day average strictly from D-2..D-8
    same_hour_hist = pd.concat(
        [mcp.shift(24 * d) for d in range(2, 9)], axis=1
    )
    new_cols["mcp_same_hour_roll_mean_7d"] = same_hour_hist.mean(axis=1)
    new_cols["mcp_same_hour_roll_std_7d"] = same_hour_hist.std(axis=1)

    new_cols["mcp_diff_48h_72h"] = new_cols["mcp_lag_48h"] - new_cols["mcp_lag_72h"]
    new_cols["mcp_diff_48h_168h"] = new_cols["mcp_lag_48h"] - new_cols["mcp_lag_168h"]
    new_cols["mcp_pct_change_48h_168h"] = (
        new_cols["mcp_lag_48h"] - new_cols["mcp_lag_168h"]
    ) / (new_cols["mcp_lag_168h"].abs() + 1e-6)

    # Origin-anchored MCP snapshot & rolling windows ending at (D-1) 10:00 IST
    new_cols["mcp_at_origin"] = _lookup_at_origin(mcp_indexed, latest_obs_ts)
    mcp_origin_24ago = mcp_indexed.shift(24)
    new_cols["mcp_origin_prev_day"] = _lookup_at_origin(mcp_origin_24ago, latest_obs_ts)
    new_cols["mcp_origin_momentum_24h"] = (
        new_cols["mcp_at_origin"] - new_cols["mcp_origin_prev_day"]
    )

    for w in (24, 72, 168):
        roll = mcp_indexed.rolling(window=w, min_periods=w)
        r_mean = _lookup_at_origin(roll.mean(), latest_obs_ts)
        r_std = _lookup_at_origin(roll.std(), latest_obs_ts)
        r_min = _lookup_at_origin(roll.min(), latest_obs_ts)
        r_max = _lookup_at_origin(roll.max(), latest_obs_ts)
        new_cols[f"mcp_roll_mean_{w}h"] = r_mean
        new_cols[f"mcp_roll_std_{w}h"] = r_std
        new_cols[f"mcp_roll_min_{w}h"] = r_min
        new_cols[f"mcp_roll_max_{w}h"] = r_max
        new_cols[f"mcp_roll_vol_{w}h"] = r_std / (np.abs(r_mean) + 1e-6)

    new_cols["mcp_roll_range_24h"] = (
        new_cols["mcp_roll_max_24h"] - new_cols["mcp_roll_min_24h"]
    )
    new_cols["mcp_spike_ratio_48h_168h"] = new_cols["mcp_lag_48h"] / (
        np.abs(new_cols["mcp_roll_mean_168h"]) + 1e-6
    )

    # Prior-day / origin-anchored bid, volume, and tightness ratios
    market_cols = [
        "purchase_bid_mw",
        "sell_bid_mw",
        "mcv_mw",
        "bid_ratio",
        "net_demand_surplus_mw",
        "clearing_rate",
    ]
    for col in market_cols:
        if col not in df.columns:
            continue
        col_idx = df.set_index("timestamp_ist")[col]
        new_cols[f"{col}_lag_48h"] = df[col].shift(48)
        new_cols[f"{col}_lag_168h"] = df[col].shift(168)
        new_cols[f"{col}_at_origin"] = _lookup_at_origin(col_idx, latest_obs_ts)
        new_cols[f"{col}_roll_mean_24h"] = _lookup_at_origin(
            col_idx.rolling(window=24, min_periods=24).mean(), latest_obs_ts
        )
        new_cols[f"{col}_roll_std_24h"] = _lookup_at_origin(
            col_idx.rolling(window=24, min_periods=24).std(), latest_obs_ts
        )
        new_cols[f"{col}_roll_mean_168h"] = _lookup_at_origin(
            col_idx.rolling(window=168, min_periods=168).mean(), latest_obs_ts
        )

    # --- 2. Weather & Load Features (strictly <= (D-1) 10:00 IST) ---
    temp_mean_idx = df.set_index("timestamp_ist")["temp_mean_5cities"]
    temp_max_idx = df.set_index("timestamp_ist")["temp_max_5cities"]
    hum_mean_idx = df.set_index("timestamp_ist")["humidity_mean_5cities"]
    wind_mean_idx = df.set_index("timestamp_ist")["wind_mean_5cities"]
    solar_mean_idx = df.set_index("timestamp_ist")["solar_mean_5cities"]

    t_lag48 = df["temp_mean_5cities"].shift(48)
    t_lag72 = df["temp_mean_5cities"].shift(72)
    t_lag168 = df["temp_mean_5cities"].shift(168)
    new_cols["temp_mean_5cities_lag_48h"] = t_lag48
    new_cols["temp_mean_5cities_lag_72h"] = t_lag72
    new_cols["temp_mean_5cities_lag_168h"] = t_lag168
    new_cols["temp_max_5cities_lag_48h"] = df["temp_max_5cities"].shift(48)
    new_cols["temp_mean_5cities_at_origin"] = _lookup_at_origin(
        temp_mean_idx, latest_obs_ts
    )

    for city in CITIES:
        t_col = f"{city}_temperature_2m"
        h_col = f"{city}_relative_humidity_2m"
        if t_col in df.columns:
            city_t48 = df[t_col].shift(48)
            new_cols[f"{city}_temperature_2m_lag_48h"] = city_t48
            new_cols[f"{city}_cdd_lag_48h"] = (city_t48 - 24.0).clip(lower=0.0)
            new_cols[f"{city}_temperature_2m_at_origin"] = _lookup_at_origin(
                df.set_index("timestamp_ist")[t_col], latest_obs_ts
            )
        if h_col in df.columns:
            new_cols[f"{city}_relative_humidity_2m_lag_48h"] = df[h_col].shift(48)

    cdd_lag48 = (t_lag48 - 24.0).clip(lower=0.0)
    cdd_lag168 = (t_lag168 - 24.0).clip(lower=0.0)
    new_cols["cdd_5cities_lag_48h"] = cdd_lag48
    new_cols["cdd_5cities_lag_168h"] = cdd_lag168
    new_cols["cdd_squared_lag_48h"] = cdd_lag48**2
    new_cols["hdd_5cities_lag_48h"] = (18.0 - t_lag48).clip(lower=0.0)

    t_origin = new_cols["temp_mean_5cities_at_origin"]
    new_cols["cdd_5cities_at_origin"] = np.clip(t_origin - 24.0, 0.0, None)
    new_cols["hdd_5cities_at_origin"] = np.clip(18.0 - t_origin, 0.0, None)

    rh_lag48 = df["humidity_mean_5cities"].shift(48)
    new_cols["humidity_mean_5cities_lag_48h"] = rh_lag48
    new_cols["humidity_mean_5cities_at_origin"] = _lookup_at_origin(
        hum_mean_idx, latest_obs_ts
    )
    new_cols["wind_mean_5cities_lag_48h"] = df["wind_mean_5cities"].shift(48)
    new_cols["wind_mean_5cities_at_origin"] = _lookup_at_origin(
        wind_mean_idx, latest_obs_ts
    )
    new_cols["solar_mean_5cities_lag_48h"] = df["solar_mean_5cities"].shift(48)
    new_cols["solar_mean_5cities_at_origin"] = _lookup_at_origin(
        solar_mean_idx, latest_obs_ts
    )

    new_cols["discomfort_index_5cities_lag_48h"] = t_lag48 - 0.55 * (
        1.0 - 0.01 * rh_lag48
    ) * (t_lag48 - 14.5)
    new_cols["temp_x_humidity_lag_48h"] = t_lag48 * (rh_lag48 / 100.0)

    # Origin-anchored rolling weather baselines & anomalies
    temp_roll_24 = _lookup_at_origin(
        temp_mean_idx.rolling(window=24, min_periods=24).mean(), latest_obs_ts
    )
    temp_roll_168 = _lookup_at_origin(
        temp_mean_idx.rolling(window=168, min_periods=168).mean(), latest_obs_ts
    )
    new_cols["temp_roll_mean_24h_past"] = temp_roll_24
    new_cols["temp_roll_mean_168h_past"] = temp_roll_168
    new_cols["temp_anomaly_7d_lag_48h"] = t_lag48 - temp_roll_168
    new_cols["temp_anomaly_7d_at_origin"] = t_origin - temp_roll_168
    new_cols["temp_diff_48h_72h"] = t_lag48 - t_lag72

    cdd_idx = (temp_mean_idx - 24.0).clip(lower=0.0)
    cdd_roll_168 = _lookup_at_origin(
        cdd_idx.rolling(window=168, min_periods=168).mean(), latest_obs_ts
    )
    new_cols["cdd_roll_mean_168h_past"] = cdd_roll_168
    new_cols["cdd_anomaly_7d_lag_48h"] = cdd_lag48 - cdd_roll_168

    precip_cols = [
        f"{c}_precipitation" for c in CITIES if f"{c}_precipitation" in df.columns
    ]
    if precip_cols:
        precip_total = df[precip_cols].sum(axis=1)
        precip_max = df[precip_cols].max(axis=1)
        precip_total_idx = pd.Series(precip_total.to_numpy(), index=df["timestamp_ist"])
        new_cols["precip_total_5cities_lag_48h"] = precip_total.shift(48)
        new_cols["precip_max_5cities_lag_48h"] = precip_max.shift(48)
        new_cols["is_raining_any_hub_lag_48h"] = (
            new_cols["precip_max_5cities_lag_48h"] > 0.1
        ).astype("float64")
        new_cols["precip_roll_sum_24h_past"] = _lookup_at_origin(
            precip_total_idx.rolling(window=24, min_periods=24).sum(), latest_obs_ts
        )

    new_cols["solar_roll_mean_24h_past"] = _lookup_at_origin(
        solar_mean_idx.rolling(window=24, min_periods=24).mean(), latest_obs_ts
    )

    # --- 3. News Signals (strictly <= D - 2 calendar date, i.e., shift >= 48h) ---
    if "news_volume" in df.columns and "news_sentiment_mean" in df.columns:
        new_cols["news_volume_lag_48h"] = df["news_volume"].shift(48)
        new_cols["news_sentiment_mean_lag_48h"] = df["news_sentiment_mean"].shift(48)
        new_cols["news_sentiment_min_lag_48h"] = df["news_sentiment_min"].shift(48)
        new_cols["news_sentiment_max_lag_48h"] = df["news_sentiment_max"].shift(48)
        new_cols["has_news_lag_48h"] = df["has_news"].shift(48)
        new_cols["news_volume_roll_mean_168h"] = (
            df["news_volume"].shift(48).rolling(window=168, min_periods=168).mean()
        )
        new_cols["news_sentiment_roll_mean_168h"] = (
            df["news_sentiment_mean"].shift(48).rolling(window=168, min_periods=168).mean()
        )

    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def add_calendar_and_regime_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic IST calendar, Indian holidays, seasons, and intraday flags."""
    ts = df["timestamp_ist"]
    dates = ts.dt.date

    cal: dict[str, pd.Series | np.ndarray] = {}
    cal["date"] = pd.Series(dates, index=df.index).astype(str)
    cal["year"] = ts.dt.year.astype("int16")
    cal["month"] = ts.dt.month.astype("int8")
    cal["day"] = ts.dt.day.astype("int8")
    cal["hour"] = ts.dt.hour.astype("int8")
    cal["day_of_week"] = ts.dt.day_of_week.astype("int8")
    cal["day_of_year"] = ts.dt.day_of_year.astype("int16")
    cal["week_of_year"] = ts.dt.isocalendar().week.astype("int16")
    cal["quarter"] = ts.dt.quarter.astype("int8")
    cal["is_weekend"] = (cal["day_of_week"] >= 5).astype("int8")

    years = sorted(cal["year"].unique().tolist())
    in_holidays = holidays.country_holidays("IN", years=years)
    cal["is_india_holiday"] = (
        pd.Series(dates, index=df.index).isin(in_holidays).astype("int8")
    )
    cal["is_holiday_or_weekend"] = (
        (cal["is_weekend"] == 1) | (cal["is_india_holiday"] == 1)
    ).astype("int8")

    season_map = {
        12: "Winter",
        1: "Winter",
        2: "Winter",
        3: "Summer",
        4: "Summer",
        5: "Summer",
        6: "Monsoon",
        7: "Monsoon",
        8: "Monsoon",
        9: "Monsoon",
        10: "Post-Monsoon",
        11: "Post-Monsoon",
    }
    season_code_map = {"Winter": 0, "Summer": 1, "Monsoon": 2, "Post-Monsoon": 3}
    cal["season_india"] = cal["month"].map(season_map)
    cal["season_code"] = cal["season_india"].map(season_code_map).astype("int8")

    cal["is_morning_ramp"] = cal["hour"].between(6, 9).astype("int8")
    cal["is_solar_midday"] = cal["hour"].between(10, 16).astype("int8")
    cal["is_evening_peak"] = cal["hour"].between(17, 22).astype("int8")
    cal["is_off_peak"] = (~cal["hour"].between(6, 22)).astype("int8")

    conditions = [
        cal["is_morning_ramp"] == 1,
        cal["is_solar_midday"] == 1,
        cal["is_evening_peak"] == 1,
    ]
    choices = ["Morning-Peak", "Solar-Hours", "Evening-Peak"]
    cal["tod_bucket"] = np.select(conditions, choices, default="Off-Peak")

    cal["hour_sin"] = np.sin(2.0 * np.pi * cal["hour"] / 24.0)
    cal["hour_cos"] = np.cos(2.0 * np.pi * cal["hour"] / 24.0)
    cal["dow_sin"] = np.sin(2.0 * np.pi * cal["day_of_week"] / 7.0)
    cal["dow_cos"] = np.cos(2.0 * np.pi * cal["day_of_week"] / 7.0)
    cal["doy_sin"] = np.sin(2.0 * np.pi * cal["day_of_year"] / 365.25)
    cal["doy_cos"] = np.cos(2.0 * np.pi * cal["day_of_year"] / 365.25)

    out = df.copy()
    for k, v in cal.items():
        out[k] = v
    return out


def build_features_from_frame(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Core deterministic feature builder (also callable directly by leakage tests)."""
    hourly_raw = raw_df[raw_df["granularity"].isin(["15min_to_hourly", "hourly"])].copy()
    grid_df = _reindex_hourly_grid(hourly_raw)
    grid_df = add_origin_safe_features(grid_df)
    grid_df = add_calendar_and_regime_features(grid_df)

    feat_df = grid_df.loc[grid_df["_has_obs"]].drop(columns=["_has_obs"]).copy()

    drop_cols = [c for c in LEAKY_CONTEMPORANEOUS_COLS if c in feat_df.columns]
    feat_df = feat_df.drop(columns=drop_cols)
    feat_df = feat_df.dropna().sort_values("timestamp_ist").reset_index(drop=True)

    # Retain only complete 24-hour delivery days
    day_counts = feat_df.groupby("date")["hour"].transform("count")
    feat_df = feat_df.loc[day_counts == 24].sort_values("timestamp_ist").reset_index(
        drop=True
    )
    return feat_df


def verify_no_leakage_or_nans(features_df: pd.DataFrame, raw_df: pd.DataFrame) -> None:
    """Assert zero NaNs, complete delivery days, and strict < (D-1) 11:00 IST provenance."""
    total_nans = int(features_df.isna().sum().sum())
    if total_nans != 0:
        bad = features_df.isna().sum()
        raise AssertionError(f"Found {total_nans} NaNs in columns: {bad[bad > 0].to_dict()}")

    leaked = [c for c in LEAKY_CONTEMPORANEOUS_COLS if c in features_df.columns]
    if leaked:
        raise AssertionError(f"Contemporaneous leaky columns present: {leaked}")

    lag24_cols = [c for c in features_df.columns if c.endswith("_lag_24h")]
    if lag24_cols:
        raise AssertionError(f"Unsafe 24h lag columns present: {lag24_cols}")

    assert (features_df["latest_obs_ist"] < features_df["forecast_origin_ist"]).all()
    day_counts = features_df.groupby("date")["hour"].count()
    assert (day_counts == 24).all(), "Incomplete delivery days found!"

    raw_lookup = raw_df.set_index("timestamp_ist")
    sample_indices = np.linspace(0, len(features_df) - 1, num=10, dtype=int)
    for idx in sample_indices:
        row = features_df.iloc[idx]
        ts = row["timestamp_ist"]
        origin_obs = row["latest_obs_ist"]
        assert origin_obs < row["forecast_origin_ist"]
        assert np.isclose(
            row["mcp_lag_48h"], raw_lookup.loc[ts - pd.Timedelta(hours=48), "mcp_rs_mwh"]
        )
        assert np.isclose(
            row["mcp_at_origin"], raw_lookup.loc[origin_obs, "mcp_rs_mwh"]
        )
        assert np.isclose(
            row["temp_mean_5cities_at_origin"],
            raw_lookup.loc[origin_obs, "temp_mean_5cities"],
        )
        expected_roll_24h = raw_lookup.loc[
            origin_obs - pd.Timedelta(hours=23) : origin_obs, "mcp_rs_mwh"
        ].mean()
        assert np.isclose(row["mcp_roll_mean_24h"], expected_roll_24h)
    logger.info(
        "Strict forecast-origin audit PASSED: 0 NaNs, complete 24h days, "
        "all observations strictly <= (D-1) 10:00 IST (< (D-1) 11:00 IST cutoff)."
    )


def build_features() -> pd.DataFrame:
    """Load market_hourly.parquet, engineer origin-safe features, verify, and save."""
    if not INPUT_PARQUET.exists():
        raise FileNotFoundError(f"Missing input parquet: {INPUT_PARQUET}")

    raw_df = pd.read_parquet(INPUT_PARQUET)
    logger.info("Loaded %s: shape=%s", INPUT_PARQUET, raw_df.shape)

    feat_df = build_features_from_frame(raw_df)
    verify_no_leakage_or_nans(feat_df, raw_df)

    OUTPUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_parquet(OUTPUT_PARQUET, index=False)

    print("\n=== Market Features Output (Strict (D-1) 11:00 IST Origin) ===")
    print(f"Saved: {OUTPUT_PARQUET}")
    print(f"Shape: {feat_df.shape} ({feat_df.shape[0]:,} rows, {feat_df.shape[1]} columns)")
    print(
        f"Date range (IST): {feat_df['timestamp_ist'].min()} -> {feat_df['timestamp_ist'].max()}"
    )
    print(f"Complete delivery days: {feat_df['date'].nunique():,}")
    print(f"Total NaNs: {int(feat_df.isna().sum().sum())}")
    return feat_df


if __name__ == "__main__":
    build_features()
