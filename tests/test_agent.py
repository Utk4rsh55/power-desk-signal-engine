import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import desk_agent, verification as v, market_feed
from src.benchmarks import T, TZ, ROOT, Y
from src.demo import run_demo


@pytest.fixture
def day(monkeypatch):
    monkeypatch.setattr(v, "fingerprint", lambda _: "test")
    return run_demo().drop(columns=v.ACTUAL).assign(scenario="restricted")


def test_agent(day):
    for q, label in [("how good is my model?", "Accuracy"), ("why did the price rise at 19:00?", "Drivers"),
                     ("when is power cheapest?", "Low"), ("which hours should I watch?", "Watchlist"),
                     ("what is the highest price?", "Peak"), ("something unrelated", "Help")]:
        assert desk_agent.answer(q,day)[0] == label
    assert "pending" in desk_agent.answer("did we beat the reference?",day)[1]
    assert "19:00" in desk_agent.answer("explain 7 pm",day)[1]
    assert desk_agent.answer("explain 25:00",day)[0]=="Help"


def test_verification_once_and_pooled_score(day,monkeypatch):
    t = day[T].iloc[0]
    first = v.save(day,t,"test")
    second = v.save(day.assign(forecast_rs_mwh=0), t, "test")
    y = day.set_index(T)[v.PRICE]
    calls = []
    def fetch(date):
        calls.append(date)
        return y
    monkeypatch.setattr(v, "fetch_actuals",fetch)
    assert v.score(v.verify(first))["MAE"] == 0
    assert v.score(v.verify(first))["Gain %"] == pytest.approx(100)
    assert calls == [t.date()]
    assert v.score(v.verify(second))["MAE"] > 0
    log = v.history()
    month = v.monthly(log,log.iloc[0])
    assert len(month)==1 and month.MAE.iloc[0]==0 and month["Scored days"].iloc[0]==1
    assert "lower" in desk_agent.verdict(v.load(first))
    np.testing.assert_array_equal(v.load(first)[v.PRICE],day[v.PRICE])


def test_wrong_dates_and_incomplete_publication(day,monkeypatch):
    first = v.save(day,day[T].iloc[0],"test")
    prices = day.set_index(T)[v.REF]
    for bad in (prices.iloc[1:], prices.shift(1), prices.shift(1,freq="D"), -prices):
        monkeypatch.setattr(v,"fetch_actuals",lambda _:bad)
        with pytest.raises(ValueError):
            v.verify(first)
    assert v.ACTUAL not in v.load(first)
    scored = v.compare(day,prices)
    assert np.isnan(v.score(scored)["Direction %"]) and np.isnan(v.score(scored)["Gain %"])


def test_actuals_aggregate_only_exact_day(monkeypatch):
    class Response:
        content=b"mock"
        def raise_for_status(self):
            pass
    def get(url,params,timeout):
        assert params["fromDate"] == params["toDate"] == "19-12-2026"
        return Response()
    monkeypatch.setattr(market_feed.requests,"get",get)
    idx = pd.date_range("2026-12-19",periods=96,freq="15min",tz=TZ)
    blocks = pd.DataFrame({Y:np.arange(96)},index=idx)
    monkeypatch.setattr(market_feed,"read_snapshot",lambda _:blocks)
    assert market_feed.fetch_actuals(idx[0]).tolist()==list(np.arange(1.5,96,4))
    blocks = blocks.drop(index=idx[-1])
    with pytest.raises(ValueError):
        market_feed.fetch_actuals(idx[0])


def test_monitor_and_saved_agent(day,monkeypatch):
    if not (ROOT/"data/processed/market_hourly.parquet").exists():
        pytest.skip("Requires local research UI")
    run = v.save(day,day[T].iloc[0],"test")
    calls = []
    def fetch(date):
        calls.append(date)
        return day.set_index(T)[v.PRICE]
    monkeypatch.setattr(v,"fetch_actuals",fetch)
    ui = AppTest.from_file(str(ROOT/"app/main.py"),default_timeout=120).run()
    assert not calls
    ui.checkbox(key=f"auto_verify_{run}").check().run()
    assert not ui.error and not ui.exception and len(calls)==1
    assert v.ACTUAL in v.load(run)
    ui.text_input(key=f"question_{run}").set_value("explain 7 pm")
    next(b for b in ui.tabs[5].button if b.label=="Ask agent").click().run()
    assert not ui.error and not ui.exception and len(calls)==1
    assert any("Top adjustment drivers" in x.value for x in ui.tabs[5].markdown)
