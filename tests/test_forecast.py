from io import StringIO

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from src.forecast import (BIDS, HOUR, ROOT, STUDY, T, TZ, WEATHER, Y, forecast,
                          future_features, hourly_market, read_market)

DAY = pd.Timestamp("2024-08-31", tz=TZ)


@pytest.fixture(scope="module")
def history():
    raw = pd.read_parquet(ROOT / "data/processed/market_hourly.parquet")
    return raw[raw[T].between(DAY-336*HOUR, DAY+23*HOUR)][[T,Y]+BIDS+WEATHER].copy()


@pytest.mark.parametrize("case", ["restricted", "published"])
def test_training_parity_and_no_delivery_prices(history, case):
    before = history[history[T] < DAY]
    x = future_features(before, DAY, case)
    model = lgb.Booster(model_file=str(STUDY / f"{case}.txt"))
    cols = model.feature_name()
    assert Y not in x and not any("news" in c or c == "hdd_5cities_at_origin" for c in cols)
    original = pd.read_parquet(ROOT / "data/processed/market_features.parquet")
    orig = original[original.date == "2024-08-31"].copy()
    orig["published_mcp"] = before[Y].tail(24).to_numpy()
    np.testing.assert_allclose(x[cols], orig[cols], atol=1e-7)
    poisoned = history.copy()
    poisoned.loc[poisoned[T] >= DAY-13*HOUR, BIDS+WEATHER] = 1e8
    poisoned.loc[poisoned[T] >= (DAY if case == "published" else DAY-13*HOUR), Y] = 1e8
    changed = future_features(poisoned, DAY, case)
    np.testing.assert_allclose(x[cols], changed[cols])
    ref = "published_mcp" if case == "published" else "mcp_same_hour_latest_known"
    expected = np.maximum(0, orig[ref] + model.predict(orig[cols]))
    output = forecast(before, DAY, case)
    np.testing.assert_allclose(output.forecast_rs_mwh, expected, atol=1e-6)
    assert list(output[T]) == list(pd.date_range(DAY, periods=24, freq="h"))


def test_csv_quarter_hours_and_bad_inputs(history):
    hourly = history.iloc[:336][[T,Y]+BIDS]
    blocks = hourly.loc[hourly.index.repeat(4)].reset_index(drop=True)
    blocks[T] += pd.to_timedelta(np.arange(len(blocks))%4*15, unit="min")
    frame = read_market(StringIO(blocks.to_csv(index=False)))
    actual = hourly_market(frame, DAY, "restricted")
    np.testing.assert_allclose(actual[Y], hourly[Y].iloc[:323])
    for invalid in [frame.drop(index=3), pd.concat([frame,frame.iloc[:1]]), frame.tail(96),
                    frame.assign(mcp_rs_mwh=np.nan), frame.drop(columns=BIDS)]:
        with pytest.raises(ValueError):
            hourly_market(invalid, DAY, "restricted")
    with pytest.raises(ValueError, match="weather"):
        future_features(history.assign(**{WEATHER[0]: np.nan}), DAY)
    with pytest.raises(ValueError, match="missing block"):
        hourly_market(hourly.iloc[:323], DAY, "published")


def test_beyond_archived_period(history):
    result = forecast(history[[T, Y]], "2024-09-01", "published")
    assert len(result) == 24 and np.isfinite(result.forecast_rs_mwh).all()
    assert result[T].min() == DAY + 24*HOUR
