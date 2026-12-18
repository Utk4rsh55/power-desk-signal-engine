"""Fast coverage of the interactive forecast path. Network calls are mocked."""
from datetime import date
import json

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import market_feed, trader_agent
from src.benchmarks import ROOT, T, TZ, Y
from src.forecast import BIDS, WEATHER, forecast, hourly_market
from src.calibration import BANDS, audit
from src.market_feed import fetch_market, news_context

DAY = pd.Timestamp("2024-09-01", tz=TZ)


def demo_frame():
    history = pd.read_parquet(ROOT/"data/processed/market_hourly.parquet", columns=[T,Y]+BIDS+WEATHER)
    return history[history[T] < DAY].tail(336)


def test_watch_and_explanations():
    frame = demo_frame()
    result = forecast(frame, DAY, explain=True)
    total = result.base_adjustment + result.other_impacts + sum(result[f"impact_{i}"] for i in (1,2,3))
    np.testing.assert_allclose(np.maximum(0, result.reference_rs_mwh+total),result.forecast_rs_mwh)
    if BANDS.exists():
        day = trader_agent.watchlist(result)
        assert day.status.ne("Uncalibrated").all()
        assert (day.lower_rs_mwh <= day.forecast_rs_mwh).all()
        day = trader_agent.watchlist(result.assign(forecast_origin_ist=DAY-pd.Timedelta(days=30)))
        assert day.status.eq("Uncalibrated").all()
        scores = audit(json.loads(BANDS.read_text()))
        assert scores["restricted"]["hours"] == 720
    with pytest.raises(ValueError, match="14-day"):
        hourly_market(frame.tail(24),DAY,"restricted")


def test_signals_and_no_stale_result(monkeypatch):
    calls = []
    def mock_fetch(delivery):
        calls.append(delivery)
        return demo_frame()
    monkeypatch.setattr(market_feed, "fetch_market", mock_fetch)
    ui = AppTest.from_file(str(ROOT/"app/main.py"), default_timeout=120).run()
    ui.radio(key="history_source").set_value("Fetch from IEX").run()
    ui.date_input(key="new_delivery").set_value(date(2024,9,1))
    ui.button(key="predict_day").click().run()
    assert not ui.exception and not ui.error
    expected = ui.tabs[1].dataframe[0].value
    ui.slider(key="prediction_hour").set_value(19).run()
    assert calls == [date(2024,9,1)] and not ui.exception
    actual = ui.tabs[4].dataframe[1].value
    np.testing.assert_allclose(expected.change_rs_mwh, actual.change_rs_mwh)
    ui.date_input(key="new_delivery").set_value(date(2024,9,2)).run()
    assert "desk_result" not in ui.session_state


def test_upload_accepts_history_then_rejects_single_day():
    ui = AppTest.from_file(str(ROOT/"app/main.py"), default_timeout=120).run()
    ui.radio(key="history_source").set_value("Upload CSV or XLSX").run()
    ui.date_input(key="new_delivery").set_value(DAY.date())
    frame = demo_frame()
    ui.file_uploader[0].upload("history.csv",frame.to_csv(index=False).encode(),"text/csv").run()
    assert not ui.exception and not ui.error
    ui.button(key="predict_day").click().run()
    assert not ui.exception and not ui.error and "desk_result" in ui.session_state
    saved = ui.session_state["desk_result"][0]
    expected = forecast(frame, DAY)
    np.testing.assert_allclose(saved.forecast_rs_mwh, expected.forecast_rs_mwh)
    ui.file_uploader[0].upload("one.csv",frame.tail(24).to_csv(index=False).encode(),"text/csv").run()
    assert not ui.exception and any("14-day" in msg.value for msg in ui.error)
    assert "desk_result" not in ui.session_state


def test_fetch_missing_and_duplicates(monkeypatch):
    class Response:
        content = b"mock"
        def raise_for_status(self):
            pass
    def get(url, params, timeout):
        assert params["fromDate"] == "18-08-2024" and params["toDate"] == "31-08-2024"
        return Response()
    monkeypatch.setattr(market_feed.requests, "get", get)
    idx = pd.date_range(end=DAY, periods=1345, freq="15min")[:-1]
    frame = pd.DataFrame(100, index=idx, columns=[Y]+BIDS)
    monkeypatch.setattr(market_feed, "read_snapshot", lambda _:frame)
    assert len(fetch_market(DAY)) == 1344
    frame.index = idx[:-1].append(idx[:1])
    with pytest.raises(ValueError, match="1,344"):
        fetch_market(DAY)


def test_news_cutoff(monkeypatch):
    class Response:
        content = b"""<rss><channel>
        <item><title>Power demand</title><pubDate>Sat, 31 Aug 2024 05:29:00 GMT</pubDate></item>
        <item><title>Late</title><pubDate>Sat, 31 Aug 2024 05:30:00 GMT</pubDate></item>
        <item><title>Undated</title></item></channel></rss>"""
        def raise_for_status(self):
            pass
    monkeypatch.setattr(market_feed.requests,"get",lambda *a,**k:Response())
    assert [r["headline"] for r in news_context(DAY-pd.Timedelta(hours=13))] == ["Power demand"]


def test_matched_benchmark():
    from src.foundation import BASE, scores, windows
    if not (BASE/"comparison.json").exists():
        pytest.skip("Run the optional pretrained benchmark first")
    prices, history = windows()
    results = pd.read_csv(BASE/"predictions.csv")
    report = json.loads((BASE/"comparison.json").read_text())
    verified = pd.read_csv(ROOT/"artifacts/verification/restricted.csv")
    assert results[T].equals(verified[T])
    assert set(report) == {"LightGBM", "Kronos-mini", "TimesFM 2.5"}
    assert len(results) == 720 and len(history) == 30
    for i, frame in enumerate(history):
        assert len(frame) == 323
        assert frame.index[-1] + pd.Timedelta(hours=14) == pd.Timestamp(results[T].iloc[i*24])
    actual = prices.loc[pd.to_datetime(results[T])].to_numpy()
    for name in report:
        assert scores(actual, results[name].to_numpy(), verified.reference_rs_mwh.to_numpy()) == pytest.approx(report[name])
