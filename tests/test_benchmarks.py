import numpy as np
import pandas as pd
import pytest

from src.benchmarks import ROOT, T, TZ, Y, audit_replay, direction, price_references


def test_exact_lags_at_boundary_and_missing_hour():
    times = pd.date_range("2024-02-28", periods=72, freq="h", tz=TZ)
    p = pd.Series(np.arange(72), index=times)
    refs = price_references(p, times[-24:])
    assert refs.latest.iloc[10] == 34 and refs.latest.iloc[11] == 11
    assert refs.prev_day.iloc[11] == 35
    with pytest.raises(ValueError, match="Missing"):
        price_references(p.drop(times[35]), times[-24:])


def test_flat_and_downward_moves():
    assert direction([2, 2, 0], [0, 3, 0], [2, 1, 1]) == (100., 2)
    score, n = direction([1], [2], [1])
    assert np.isnan(score) and n == 0


def test_replay_and_signal_scores():
    p = pd.read_parquet(ROOT / "data/processed/market_hourly.parquet", columns=[T,Y]).set_index(T)[Y]
    from src.evaluate import historical_replay
    frame, _ = historical_replay()
    a = audit_replay(frame, p)
    assert a.loc["prev_day", "MAE"] == pytest.approx(675.8695)
    assert a.loc["lightgbm", "latest"] == pytest.approx(68.003694)
    assert a.loc["lightgbm", "latest_n"] == 7579
    assert a.loc["lightgbm", "lag48_n"] == 7629
    with pytest.raises(ValueError):
        audit_replay(frame.iloc[1:], p)
