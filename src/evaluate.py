"""Historical price replays. Only the retained LightGBM model supplies attributions."""
import json

import numpy as np
import pandas as pd

from src.benchmarks import ROOT, HOUR, T, TZ, Y, audit_replay, direction
from src.forecast import REFERENCES, load_model
from src.calibration import fingerprint

DATA = ROOT / "data/processed"
FOUNDATION = ROOT / "artifacts/foundation"
VERIFICATION = ROOT / "artifacts/verification"
MODELS = {"lightgbm": "LightGBM", "TimesFM 2.5": "TimesFM 2.5", "Kronos-mini": "Kronos-mini"}


def historical_replay():
    """Rebuild 365 days from the same ordered features and frozen booster used in the app."""
    model = load_model("restricted")
    cols = model.feature_name()
    frame = pd.read_parquet(DATA/"market_features.parquet",
                            columns=[T, Y, "forecast_origin_ist"] + cols)
    frame = frame.set_index(T).sort_index().loc["2023-09-02":"2024-08-31"]
    expected = pd.date_range("2023-09-02", periods=8760, freq="h", tz=TZ)
    if not frame.index.equals(expected) or not np.isfinite(frame[cols].to_numpy()).all():
        raise ValueError("Expected one complete year of finite hourly inputs.")
    inputs = frame[cols]
    ref = frame[REFERENCES["restricted"]]
    predicted = (ref + model.predict(inputs, num_threads=2)).clip(lower=0)
    result = frame[[Y, "forecast_origin_ist"]].assign(
        latest=ref, lag48=frame.mcp_lag_48h, lightgbm=predicted).reset_index()
    prices = pd.read_parquet(DATA/"market_hourly.parquet", columns=[T, Y]).set_index(T)[Y]
    audit_replay(result, prices)
    values = model.predict(inputs, pred_contrib=True, num_threads=2)
    shap = pd.DataFrame(values, columns=cols+["base"], index=frame.index)
    raw = ref + shap.sum(axis=1)
    if not np.isfinite(values).all() or not np.allclose(raw.clip(lower=0), predicted, atol=1e-6, rtol=0):
        raise ValueError("LightGBM contributions failed to reconstruct the forecast.")
    shap["floor"] = (-raw).clip(lower=0)
    return result, shap


def november_replay():
    """Join the matched benchmark on exact delivery time, never on row position alone."""
    def read(path):
        df = pd.read_csv(path)
        df[T] = pd.to_datetime(df[T], utc=True).dt.tz_convert(TZ)
        expected = pd.date_range("2026-11-01", periods=720, freq="h", tz=TZ)
        if not pd.DatetimeIndex(df[T]).equals(expected):
            raise ValueError("November replay has missing, shifted or duplicate hours.")
        return df.set_index(T)

    actual = read(VERIFICATION/"restricted.csv")
    verified = json.loads((VERIFICATION/"november_2026.json").read_text())["restricted"]
    if verified["model_sha256"] != fingerprint("restricted"):
        raise ValueError("The forecast model has changed. Regenerate the November replay and comparison.")
    pred = read(FOUNDATION/"predictions.csv").rename(columns={"LightGBM":"lightgbm"})
    origin = pd.to_datetime(actual.forecast_origin_ist, utc=True).dt.tz_convert(TZ)
    if (not actual.scenario.eq("restricted").all()
            or not (origin == actual.index.normalize()-13*HOUR).all()
            or not np.allclose(actual.reference_rs_mwh+actual.change_rs_mwh,
                               actual.forecast_rs_mwh, atol=1e-6, rtol=0)
            or not np.allclose(actual.forecast_rs_mwh, pred.lightgbm, atol=1e-6, rtol=0)):
        raise ValueError("Benchmark and restricted validation runs differ.")
    result = pred[list(MODELS)].assign(latest=actual.reference_rs_mwh, forecast_origin_ist=origin)
    result[Y] = actual[Y]
    if not np.isfinite(result[[*MODELS, "latest", Y]].to_numpy()).all():
        raise ValueError("Incomplete benchmark predictions or observations.")
    saved = json.loads((FOUNDATION/"comparison.json").read_text())
    for name, label in MODELS.items():
        err = result[name] - actual[Y]
        pct, n = direction(actual[Y], result[name], result.latest)
        metrics = [err.abs().mean(), np.sqrt((err**2).mean()), pct, n]
        if not np.allclose(metrics, [saved[label][k] for k in ("mae","rmse","direction_pct","nonflat")]):
            raise ValueError(f"Saved scores for {label} differ from the hourly predictions.")
    return result.reset_index()


def smape(actual, prediction):
    """Symmetric MAPE (%) guarding near-zero denominators."""
    y = np.asarray(actual, dtype=float)
    p = np.asarray(prediction, dtype=float)
    denom = np.abs(y) + np.abs(p)
    valid = denom >= 1.0
    if not valid.any():
        return float(np.nan)
    return float(200.0 * np.mean(np.abs(p[valid] - y[valid]) / denom[valid]))


def safe_mape(actual, prediction, min_price=1.0):
    """MAPE (%) excluding prices below min_price INR/MWh."""
    y = np.asarray(actual, dtype=float)
    p = np.asarray(prediction, dtype=float)
    valid = np.abs(y) >= min_price
    if not valid.any():
        return float(np.nan)
    return float(100.0 * np.mean(np.abs(p[valid] - y[valid]) / np.abs(y[valid])))


def summary(df):
    rows = []
    for name in [*MODELS, "latest", "lag48"]:
        if name not in df:
            continue
        error = df[name] - df[Y]
        pct, n = direction(df[Y], df[name], df.latest)
        rows.append({"Model": MODELS.get(name, "Same hour" if name=="latest" else "48 h persistence"),
                     "MAE":error.abs().mean(), "RMSE":np.sqrt((error**2).mean()),
                     "MAPE %":safe_mape(df[Y], df[name]),
                     "sMAPE %":smape(df[Y], df[name]),
                     "Direction %":pct, "Non-flat hours":n})
    return pd.DataFrame(rows).set_index("Model").sort_values("MAE")


def sliced_summary(df, models=None):
    """Slice MAE, RMSE, MAPE, sMAPE, and directional accuracy across grid regimes."""
    times = pd.DatetimeIndex(df[T]).tz_convert(TZ)
    hours = times.hour
    months = times.month
    day_std = df.groupby(times.normalize())[Y].transform("std")
    q75 = day_std.quantile(0.75)

    hour_bucket = np.select(
        [hours.isin([6, 7, 8, 9]), hours.isin(range(10, 17)), hours.isin(range(17, 23))],
        ["Morning Peak (06-09)", "Solar Hours (10-16)", "Evening Peak (17-22)"],
        default="Off-Peak (23, 00-05)",
    )
    day_type = np.where(times.day_of_week < 5, "Weekday", "Weekend")
    season = np.select(
        [months.isin([12, 1, 2]), months.isin([3, 4, 5]), months.isin([6, 7, 8, 9])],
        ["Winter (Dec-Feb)", "Summer (Mar-May)", "Monsoon (Jun-Sep)"],
        default="Post-Monsoon (Oct-Nov)",
    )
    vol_regime = np.where(day_std >= q75, "High Volatility (>=Q75 daily std)", "Normal Volatility (<Q75)")

    slice_defs = [
        ("Hour Bucket", hour_bucket),
        ("Day Type", day_type),
        ("Season", season),
        ("Volatility (retrospective)", vol_regime),
    ]
    candidates = models or [m for m in [*MODELS, "latest", "lag48"] if m in df]
    rows = []
    for dimension, labels in slice_defs:
        for seg in pd.unique(labels):
            sub = df.loc[labels == seg]
            if sub.empty:
                continue
            for name in candidates:
                if name not in sub:
                    continue
                err = sub[name] - sub[Y]
                pct, n = direction(sub[Y], sub[name], sub.latest)
                rows.append({
                    "Dimension": dimension,
                    "Slice": seg,
                    "Model": MODELS.get(name, "Same hour" if name == "latest" else "48 h persistence"),
                    "Hours": len(sub),
                    "MAE": float(err.abs().mean()),
                    "RMSE": float(np.sqrt((err ** 2).mean())),
                    "MAPE %": safe_mape(sub[Y], sub[name]),
                    "sMAPE %": smape(sub[Y], sub[name]),
                    "Direction %": pct,
                    "Non-flat hours": n,
                })
    return pd.DataFrame(rows)
