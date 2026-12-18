"""Runs without exchange files, trained models, network access or PyTorch."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import forecast, ingest
from src.benchmarks import ROOT, T, TZ, Y
from src.demo import run_demo
from src.validate_recent import metrics, read_snapshot


def test_example():
    d = run_demo()
    assert len(d) == 24 and d.scenario.eq("synthetic").all()
    assert d.status.isin(["Watch","No clear signal"]).all()
    assert (d.lower_rs_mwh <= d.forecast_rs_mwh).all()
    assert (d.upper_rs_mwh >= d.forecast_rs_mwh).all()
    assert d[T].is_unique and d[T].min() > d.forecast_origin_ist.max()
    assert np.isfinite(d.forecast_rs_mwh).all()
    np.testing.assert_allclose(d.forecast_rs_mwh-d.reference_rs_mwh, d.change_rs_mwh)


def test_demo_ui_without_bundle(monkeypatch, tmp_path):
    from datetime import date
    from streamlit.testing.v1 import AppTest
    from src import market_feed, verification
    from src.demo import synthetic_history
    from src.forecast import BIDS, WEATHER
    is_file = Path.is_file
    def no_bundle(path):
        if ROOT / "data" in path.parents or ROOT / "artifacts" in path.parents:
            return False
        return is_file(path)
    monkeypatch.setattr(Path, "is_file", no_bundle)
    monkeypatch.setattr(verification, "DB", tmp_path / "forecasts.sqlite3")
    hist = synthetic_history(start=pd.Timestamp("2024-08-15", tz=TZ), periods=20*24)
    monkeypatch.setattr(market_feed, "fetch_market", lambda d: hist[hist[T] < "2024-09-01"][[T, Y]+BIDS+WEATHER].tail(336))
    ui = AppTest.from_file(str(ROOT/"app/main.py"), default_timeout=90).run()
    assert not ui.exception and not ui.error and not ui.warning
    assert [t.label for t in ui.tabs] == [
        "Market Overview", "Price Forecasting", "Model Comparison",
        "Explainable AI", "Market Signals", "Desk Agent"]
    assert all(tab.get("plotly_chart") for tab in ui.tabs[:5])
    assert ui.tabs[5].text_input
    ui.date_input(key="new_delivery").set_value(date(2024, 9, 1))
    ui.button(key="predict_day").click().run()
    assert not ui.exception and not ui.error and not ui.warning
    frame = ui.tabs[1].dataframe[0].value
    assert len(frame) == 24 and frame.timestamp_ist.dt.strftime("%Y-%m-%d").eq("2024-09-01").all()
    assert np.isfinite(frame.forecast_rs_mwh).all()
    assert ui.session_state["desk_result"][0].scenario.eq("restricted").all()
    assert len(ui.tabs[1].get("download_button")) == 2
    assert len(ui.tabs[4].dataframe[1].value) == 24


def test_source_blocks_and_invalid_time():
    def page(period):
        record = dict(date="30-11-2026", period=period, purchase_bid="501", sell_bid="456",
                      mcv="200", mcp="3789.1", final_scheduled_volume="198")
        data = json.dumps({"product":"day-ahead-market", "reportData":{"records":[record]}},
                          separators=(",",":"))
        return "self.__next_f.push([1," + json.dumps(data) + "])"
    table = read_snapshot(page("23:45 - 24:00"))
    assert table.index[0] == pd.Timestamp("2026-11-30 23:45", tz=TZ)
    assert table[Y].iloc[0] == 3789.1
    with pytest.raises(ValueError, match="time block"):
        read_snapshot(page("23:45 - 24:15"))
    with pytest.raises(ValueError, match="Unrecognized"):
        read_snapshot("<html>No data</html>")


def test_scoring_uses_each_reference():
    df = pd.DataFrame({Y:[1.,3.,2.], "reference_rs_mwh":[2.,2.,2.],
                       "forecast_rs_mwh":[1.,3.,2.]}, index=pd.date_range("2026-11-01",periods=3,freq="h",tz=TZ))
    scores = metrics(df)
    assert scores["nonflat"] == 2 and scores["direction_pct"] == 100
    assert scores["gain_pct"] == 100 and scores["days_better"] == 1


def test_weather_opt_in_and_city_count(monkeypatch):
    # Simulate an empty weather cache without making or modifying any files.
    exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda p: False if p.name == "weather_open_meteo_cache.parquet" else exists(p))
    times = pd.date_range("2025-01-01", periods=24, freq="h", tz=TZ)
    calls = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            block = dict(time=times.strftime("%Y-%m-%dT%H:%M").tolist(),
                         **{k:[1.0]*len(times) for k in ingest.WEATHER_VARS})
            return [{"hourly":block}] * (5 if len(calls)==1 else 4)

    def get(url, *, params, timeout):
        calls.append(url)
        assert set(params) == {"latitude","longitude","timezone","start_date","end_date","hourly"}
        return Response()

    monkeypatch.setattr(ingest.requests, "get", get)
    with pytest.raises(ValueError, match="Missing weather"):
        forecast.weather_history(times)
    assert not calls
    result = forecast.weather_history(times, online=True)
    assert len(result) == 24 and result.set_index(T).index.equals(times)
    assert set(result.columns) == set(forecast.WEATHER+[T])
    with pytest.raises(ValueError, match="cities"):
        forecast.weather_history(times, online=True)
