"""Streamlit checks against the retained research bundle."""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.benchmarks import ROOT, T
from src.evaluate import FOUNDATION, MODELS, november_replay
from src.trader_agent import MarketSignalEngine

MAIN = ROOT/"app/main.py"


def app():
    return AppTest.from_file(str(MAIN), default_timeout=100).run()


def check(ui):
    assert not ui.exception and not ui.error and not ui.warning


def test_tabs_and_scores():
    ui = app()
    check(ui)
    assert [t.label for t in ui.tabs] == [
        "Market Overview","Price Forecasting","Model Comparison","Explainable AI","Market Signals","Desk Agent"]
    assert all(tab.get("plotly_chart") for tab in ui.tabs[:5])
    assert ui.tabs[5].text_input
    assert ui.tabs[1].get("download_button")
    scores = ui.tabs[2].dataframe[0].value
    assert scores.MAE.idxmin() == "LightGBM"
    if (FOUNDATION/"comparison.json").exists():
        assert set(scores.index) == {*MODELS.values(), "Same hour"}
        assert scores.loc["LightGBM", "MAE"] == pytest.approx(652.92)
        assert scores.loc["LightGBM","Direction %"] == pytest.approx(72.78)
    assert ui.selectbox(key="forecast_model").value == "lightgbm"


def test_forecast_demo(monkeypatch, tmp_path):
    from src import market_feed, verification
    from src.benchmarks import TZ, Y
    from src.forecast import BIDS, WEATHER
    monkeypatch.setattr(verification, "DB", tmp_path / "forecasts.sqlite3")
    history = pd.read_parquet(ROOT/"data/processed/market_hourly.parquet", columns=[T, Y]+BIDS+WEATHER)
    day = pd.Timestamp("2024-09-01", tz=TZ)
    monkeypatch.setattr(market_feed, "fetch_market", lambda d: history[history[T] < day].tail(336))
    ui = app()
    ui.date_input(key="new_delivery").set_value(date(2024, 9, 1))
    ui.button(key="predict_day").click().run()
    check(ui)
    frame = ui.tabs[1].dataframe[0].value
    assert len(frame) == 24 and frame.timestamp_ist.dt.date.unique().tolist() == [date(2024,9,1)]
    assert np.isfinite(frame.forecast_rs_mwh).all()
    assert len(ui.tabs[1].get("download_button")) == 2
    assert len(ui.tabs[4].dataframe[1].value) == 24


def test_interactive_controls():
    ui = app()
    for key in ["forecast","signal","explain"]:
        ui.date_input(key=key+"_date").set_value(date(2024,8,31))
    ui.selectbox(key="explain_hour").select(19).run()
    check(ui)
    day = ui.tabs[1].dataframe[0].value
    signals = ui.tabs[4].dataframe[0].value
    assert len(day) == len(signals) == 24
    np.testing.assert_allclose(signals.Change,day.LightGBM-day["Same hour"],atol=.002)
    assert f"{day.LightGBM.iloc[19]:,.2f}" in ui.tabs[3].markdown[0].value
    ui.date_input[0].set_value((date(2025,1,1),date(2025,1,2))).run()
    assert ui.warning and not ui.exception


def test_november_model_switching():
    if not (FOUNDATION/"comparison.json").is_file():
        pytest.skip("Optional pretrained comparison is absent")
    ui = app()
    saved = november_replay()
    for key in ["forecast","signal"]:
        ui.radio(key=key+"_period").set_value("November 2026")
    ui.run()
    for i, model in enumerate(MODELS):
        when = date(2026,11,30-i)
        for key in ["forecast","signal"]:
            ui.date_input(key=key+"_nov_date").set_value(when)
            ui.selectbox(key=key+"_model").select(model)
        ui.run()
        check(ui)
        rows = saved[saved[T].dt.date==when]
        np.testing.assert_allclose(ui.tabs[1].dataframe[0].value.iloc[:,1],rows[model],atol=.001)
        np.testing.assert_allclose(ui.tabs[4].dataframe[0].value.Change,rows[model]-rows.latest,atol=.001)
    ui.radio(key="forecast_period").set_value("Sep 2023 – Aug 2024").run()
    check(ui)
    assert ui.selectbox(key="forecast_model").value=="lightgbm"


def test_missing_artifact(monkeypatch):
    original = Path.stat
    def absent(path,*args,**kwargs):
        if path == ROOT/"data/processed/market_features.parquet":
            raise FileNotFoundError(2,"Missing",str(path))
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,"stat",absent)
    ui = app()
    assert not ui.exception
    assert any("Missing artifact" in msg.value for msg in ui.warning)


def test_signal_reference_and_zero():
    day = pd.DataFrame({T:pd.date_range("2024-03-01",periods=24,tz="Asia/Kolkata",freq="h"),
                        "latest":np.arange(24), "lightgbm":np.arange(24)+3})
    signals = MarketSignalEngine.indicators(day,"lightgbm")
    assert np.isnan(signals.loc[0,"Change %"])
    np.testing.assert_allclose(signals.Magnitude,abs(day.lightgbm-day.latest))
    with pytest.raises(ValueError):
        MarketSignalEngine.indicators(day.iloc[1:],"lightgbm")
    with pytest.raises(ValueError):
        MarketSignalEngine.indicators(day,"unknown")
