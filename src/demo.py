"""Offline demonstration. All market and weather inputs here are synthetic."""
import numpy as np
import pandas as pd

from src.benchmarks import HOUR, T, TZ, Y
from src.build_features import add_calendar_and_regime_features, add_origin_safe_features
from src.experiments import fit_adjustment
from src.forecast import BIDS, CITIES, REFERENCES, add_aggregate_weather_features, forecast
from src.trader_agent import watchlist


def synthetic_history():
    """A reproducible classroom example with a weekday effect and evening demand peak."""
    rng = np.random.default_rng(42)
    t = pd.date_range("2024-01-01", periods=180*24, freq="h", tz=TZ)
    h = t.hour.to_numpy()
    evening = np.exp(-((h-19)/2)**2)
    sun = np.maximum(0, np.cos((h-12)*np.pi/12))
    frame = pd.DataFrame({T: t})
    for city in CITIES:
        frame[city+"_temperature_2m"] = 20 + t.day_of_year/16 + 6*sun + rng.normal(0, 2, len(t))
        frame[city+"_relative_humidity_2m"] = rng.uniform(30, 80, len(t))
        frame[city+"_shortwave_radiation"] = sun * rng.uniform(400, 900, len(t))
        frame[city+"_wind_speed_10m"] = rng.uniform(1, 18, len(t))
        frame[city+"_precipitation"] = rng.binomial(1, .06, len(t))
    frame = add_aggregate_weather_features(frame)
    frame[BIDS[0]] = 8500 + 2000*evening + 900*(t.day_of_week<5) + rng.normal(0, 200, len(t))
    frame[BIDS[1]] = 10000 + 2600*sun + rng.normal(0, 350, len(t))
    frame[BIDS[2]] = np.minimum(frame[BIDS[0]], frame[BIDS[1]]) * .66
    frame[Y] = (3600 + .44*(frame[BIDS[0]]-frame[BIDS[1]]) + 1100*evening
                + 80*frame.cdd_5cities + rng.normal(0, 200, len(t))).clip(lower=100)
    return frame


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
