"""Offline demonstration. All market and weather inputs here are synthetic."""
import hashlib

import numpy as np
import pandas as pd

from src.benchmarks import HOUR, T, TZ, Y, audit_replay, price_references
from src.build_features import add_calendar_and_regime_features, add_origin_safe_features, build_features_from_frame
from src.experiments import fit_adjustment, groups
from src.forecast import BIDS, CITIES, REFERENCES, WEATHER, add_aggregate_weather_features, forecast
from src.trader_agent import watchlist
from src.train_models import NON_FEATURE_COLS


def synthetic_history(start="2024-01-01", periods=180 * 24):
    """A reproducible classroom example with a weekday effect and evening demand peak."""
    rng = np.random.default_rng(42)
    t = pd.date_range(start, periods=periods, freq="h", tz=TZ)
    h = t.hour.to_numpy()
    evening = np.exp(-((h - 19) / 2) ** 2)
    sun = np.maximum(0, np.cos((h - 12) * np.pi / 12))
    seasonal = 4.5 * np.sin(2 * np.pi * (t.day_of_year.to_numpy() - 80) / 365.25)
    frame = pd.DataFrame({T: t})
    for city in CITIES:
        frame[city + "_temperature_2m"] = 24 + seasonal + 6 * sun + rng.normal(0, 2, len(t))
        frame[city + "_relative_humidity_2m"] = rng.uniform(30, 80, len(t))
        frame[city + "_shortwave_radiation"] = sun * rng.uniform(400, 900, len(t))
        frame[city + "_wind_speed_10m"] = rng.uniform(1, 18, len(t))
        frame[city + "_precipitation"] = rng.binomial(1, .06, len(t))
    frame = add_aggregate_weather_features(frame)
    frame[BIDS[0]] = 8500 + 2000 * evening + 900 * (t.day_of_week < 5) + rng.normal(0, 200, len(t))
    frame[BIDS[1]] = 10000 + 2600 * sun + rng.normal(0, 350, len(t))
    frame[BIDS[2]] = np.minimum(frame[BIDS[0]], frame[BIDS[1]]) * .66
    frame[Y] = (3600 + .44 * (frame[BIDS[0]] - frame[BIDS[1]]) + 1100 * evening
                + 80 * frame.cdd_5cities + rng.normal(0, 200, len(t))).clip(lower=100)
    frame["bid_ratio"] = frame[BIDS[0]] / frame[BIDS[1]]
    frame["net_demand_surplus_mw"] = frame[BIDS[0]] - frame[BIDS[1]]
    frame["clearing_rate"] = frame[BIDS[2]] / frame[BIDS[0]]
    frame["granularity"] = "hourly"
    frame["source_file"] = "synthetic_dam.parquet"
    return frame


def synthetic_workspace():
    """Build a self-contained 6-tab demo workspace from purely synthetic history."""
    start = pd.Timestamp("2023-03-01", tz=TZ)
    end = pd.Timestamp("2024-09-01 23:00", tz=TZ)
    periods = int((end - start) / HOUR) + 1
    hourly = synthetic_history(start=start, periods=periods)

    # Keep the replay year aligned with the 2023-09-02..2024-08-31 window and hold out 2024-09-01.
    features = build_features_from_frame(hourly[hourly[T] < "2024-09-01"]).set_index(T).sort_index()
    prices = hourly.set_index(T)[Y]
    refs = price_references(prices, features.index)
    features["published_mcp"] = refs.prev_day

    g = groups([c for c in features.columns if c not in NON_FEATURE_COLS and c != "published_mcp"])
    curated = {
        "P": [
            "mcp_same_hour_latest_known", "mcp_lag_48h", "mcp_lag_72h", "mcp_lag_168h",
            "mcp_lag_336h", "mcp_same_hour_roll_mean_7d", "mcp_same_hour_roll_std_7d",
            "mcp_at_origin", "mcp_origin_momentum_24h", "mcp_roll_mean_24h",
            "mcp_roll_std_24h", "mcp_roll_mean_168h",
        ],
        "C": [
            "hour", "day_of_week", "is_weekend", "is_india_holiday", "month",
            "hour_sin", "hour_cos", "dow_sin", "dow_cos", "season_code",
        ],
        "M": [
            "purchase_bid_mw_lag_48h", "sell_bid_mw_lag_48h", "mcv_mw_lag_48h",
            "bid_ratio_lag_48h", "net_demand_surplus_mw_lag_48h", "clearing_rate_lag_48h",
            "purchase_bid_mw_at_origin", "net_demand_surplus_mw_at_origin",
        ],
        "W": [
            "temp_mean_5cities_at_origin", "temp_mean_5cities_lag_48h", "cdd_5cities_at_origin",
            "humidity_mean_5cities_at_origin", "solar_mean_5cities_at_origin",
            "wind_mean_5cities_at_origin", "temp_anomaly_7d_at_origin",
        ],
    }
    restricted_cols = [c for key in ("P", "C", "M", "W") for c in curated[key] if c in g[key]]
    published_cols = [c for key in ("P", "C", "W") for c in curated[key] if c in g[key]] + ["published_mcp"]

    train = features.loc[: "2023-07-16 23:00"]
    cal = features.loc["2023-07-18" : "2023-08-30"]
    eval_df = features.loc["2023-09-02" : "2024-08-31"]

    models = {}
    radii = {}
    hashes = {}
    for case, cols in (("restricted", restricted_cols), ("published", published_cols)):
        ref = REFERENCES[case]
        model = fit_adjustment(train, cols, ref)
        booster = model.booster_
        cal_pred = np.maximum(0, cal[ref].to_numpy() + booster.predict(cal[booster.feature_name()], num_threads=2))
        cal_err = pd.Series(np.abs(cal[Y].to_numpy() - cal_pred), index=cal.index)
        rad = cal_err.groupby(cal_err.index.hour).quantile(.80, interpolation="higher")
        models[case] = booster
        radii[case] = rad.reindex(range(24)).to_numpy(dtype=float)
        hashes[case] = hashlib.sha256(booster.model_to_string().encode("utf-8")).hexdigest()

    r_model = models["restricted"]
    r_cols = r_model.feature_name()
    inputs = eval_df[r_cols]
    ref = eval_df[REFERENCES["restricted"]]
    predicted = (ref + r_model.predict(inputs, num_threads=2)).clip(lower=0)
    replay = eval_df[[Y, "forecast_origin_ist"]].assign(
        latest=ref, lag48=eval_df.mcp_lag_48h, lightgbm=predicted).reset_index()
    audit_replay(replay, prices)

    values = r_model.predict(inputs, pred_contrib=True, num_threads=2)
    shap = pd.DataFrame(values, columns=r_cols + ["base"], index=eval_df.index)
    raw = ref + shap.sum(axis=1)
    if not np.isfinite(values).all() or not np.allclose(raw.clip(lower=0), predicted, atol=1e-6, rtol=0):
        raise ValueError("Synthetic LightGBM contributions failed to reconstruct the forecast.")
    shap["floor"] = (-raw).clip(lower=0)

    daily = (hourly.assign(date=hourly[T].dt.strftime("%Y-%m-%d"))
             .groupby("date", as_index=False)
             .agg(totalmcvmwh=("mcv_mw", "sum"), mcprsmwh=(Y, "mean"))
             .assign(iex_segment="DAM (Simulated)")
             [["date", "iex_segment", "totalmcvmwh", "mcprsmwh"]])

    return {
        "hourly": hourly,
        "daily": daily,
        "replay": replay,
        "shap": shap,
        "models": models,
        "radii": radii,
        "hashes": hashes,
    }


def run_demo():
    frame = synthetic_history()
    delivery = frame[T].iloc[-1].normalize()
    # Keep one embargo day on each side of a 45-day error calibration window.
    features = add_calendar_and_regime_features(add_origin_safe_features(frame[frame[T] < delivery - 24*HOUR].copy()))
    training = features[features[T] < delivery - 47*24*HOUR]
    calibration = features[features[T] >= delivery - 46*24*HOUR]
    ref = REFERENCES["restricted"]
    cols = [ref, "mcp_lag_48h", "mcp_lag_168h", "mcp_same_hour_roll_mean_7d",
            "hour_sin", "hour_cos", "day_of_week", "is_weekend",
            "purchase_bid_mw_lag_48h", "temp_mean_5cities_at_origin"]
    model = fit_adjustment(training.dropna(subset=cols), cols, ref)
    estimated = np.maximum(0, calibration[ref] + model.predict(calibration[model.feature_name_]))
    errors = (estimated - calibration[Y]).abs()
    radius = errors.groupby(calibration[T].dt.hour).quantile(.80, interpolation="higher")
    history = frame[frame[T] < delivery - 13*HOUR]
    result = forecast(history, delivery, model=model.booster_, explain=True)
    result["actual_rs_mwh"] = frame[Y].tail(24).to_numpy()
    result["scenario"] = "synthetic"
    return watchlist(result, synthetic_radius=radius)


if __name__ == "__main__":
    print(run_demo().to_csv(index=False, lineterminator="\n"), end="")
