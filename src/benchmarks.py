"""Audit same-hour references and LightGBM replay alignment."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = "timestamp_ist"
Y = "mcp_rs_mwh"
TZ = "Asia/Kolkata"
HOUR = pd.Timedelta(hours=1)


def direction(actual, prediction, reference):
    """Percentage of correct signs among non-flat actual moves, and denominator."""
    y, p, ref = np.broadcast_arrays(actual, prediction, reference)
    if not np.isfinite([y, p, ref]).all():
        raise ValueError("Direction needs finite prices")
    moves = y != ref
    count = int(moves.sum())
    if not count:
        return np.nan, 0
    correct = np.sign(p[moves] - ref[moves]) == np.sign(y[moves] - ref[moves])
    return float(100 * correct.mean()), count


def price_references(prices, times):
    """Look up exact IST timestamps, even across a boundary or a gap.

    prev_day is a separate scenario conditional on a published D-1 DAM curve.
    Only the two historical references obey the old delivery-time cutoff.
    """
    times = pd.DatetimeIndex(times)
    if times.tz is None or prices.index.tz is None or not prices.index.is_unique:
        raise ValueError("Use timezone-aware data and unique source timestamps")
    times = times.tz_convert(TZ)
    if not times.is_unique or not (times == times.floor("h")).all():
        raise ValueError("Expected unique hourly delivery timestamps")
    refs = pd.DataFrame(index=times)
    for hours, name in [(24, "prev_day"), (48, "lag48")]:
        refs[name] = prices.reindex(times - hours * HOUR).to_numpy()
    if not np.isfinite(refs.to_numpy()).all():
        raise ValueError("Missing same-hour price history for 24 h or 48 h")
    refs["latest"] = refs.prev_day.where(times.hour <= 10, refs.lag48)
    return refs


def audit_replay(frame, prices):
    d = frame.set_index(T).sort_index().copy()
    refs = price_references(prices, d.index)
    expected = pd.date_range(d.index.min().normalize(), d.index.max().normalize() + 23*HOUR, freq="h")
    if not d.index.equals(expected) or not (d.forecast_origin_ist == d.index.normalize() - 13*HOUR).all():
        raise ValueError("Incomplete delivery days or incorrect forecast origin")
    for col in ["latest", "lag48"]:
        np.testing.assert_allclose(d[col], refs[col], rtol=0, atol=1e-6)
    np.testing.assert_allclose(d[Y], prices.reindex(d.index), rtol=0, atol=1e-6)
    d["prev_day"] = refs.prev_day
    rows = {}
    for name in ["latest", "lag48", "prev_day", "lightgbm"]:
        row = {"MAE": (d[name] - d[Y]).abs().mean()}
        for ref in ["latest", "lag48"]:
            row[ref], row[ref + "_n"] = direction(d[Y], d[name], d[ref])
        rows[name] = row
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    from src.evaluate import historical_replay
    test, _ = historical_replay()
    prices = pd.read_parquet(ROOT / "data/processed/market_hourly.parquet", columns=[T,Y]).set_index(T)[Y]
    print("prev_day assumes the complete prior DAM price curve was published.")
    print("Direction columns are named after their reference. *_n counts non-flat actuals.")
    print(audit_replay(test, prices).round(3))

