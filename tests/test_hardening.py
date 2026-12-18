"""Focused unit tests for P0/P1 hardening without slow network calls."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import desk_agent, evaluate, forecast, foundation, ingest, trader_agent
from src.benchmarks import HOUR, T, TZ, Y


def test_partial_weather_upload_triggers_online_lookup(monkeypatch):
    day = pd.Timestamp("2024-09-01", tz=TZ)
    times = pd.date_range(day - 336 * HOUR, day - 13 * HOUR, inclusive="left", freq="h", tz=TZ)
    frame = pd.DataFrame({
        T: times,
        Y: np.full(len(times), 4000.0),
        "purchase_bid_mw": np.full(len(times), 8000.0),
        "sell_bid_mw": np.full(len(times), 9000.0),
        "mcv_mw": np.full(len(times), 6000.0),
        # Partial weather: only one city column supplied in the upload
        "delhi_temperature_2m": np.full(len(times), 30.0),
    })

    exists = forecast.Path.exists
    monkeypatch.setattr(
        forecast.Path,
        "exists",
        lambda p: False if p.name == "weather_open_meteo_cache.parquet" else exists(p),
    )
    called = []

    def fake_fetch(url, params, city_names):
        called.append(url)
        out = pd.DataFrame({T: times})
        for c in city_names:
            for v in ingest.WEATHER_VARS:
                out[f"{c}_{v}"] = 25.0
        return out

    monkeypatch.setattr(forecast, "_fetch_open_meteo_chunk", fake_fetch)
    features = forecast.future_features(frame, day, case="restricted", online=True)
    assert len(called) == 1
    assert len(features) == 24
    assert "temp_mean_5cities_at_origin" in features.columns


def test_ingest_news_drops_undated_and_uses_cache_offline(monkeypatch, tmp_path):
    cache_path = tmp_path / "news_cache.parquet"
    monkeypatch.setattr(ingest, "NEWS_CACHE_PARQUET", cache_path)
    monkeypatch.setattr(ingest, "PROCESSED_DIR", tmp_path)

    rss_xml = b"""<rss><channel>
    <item><title>Dated power headline</title><pubDate>Tue, 10 Nov 2026 04:00:00 GMT</pubDate></item>
    <item><title>Undated headline must drop</title></item>
    </channel></rss>"""

    class OkResp:
        content = rss_xml
        def raise_for_status(self):
            pass

    monkeypatch.setattr(ingest.requests, "get", lambda *a, **k: OkResp())
    online_df = ingest.fetch_power_news_sentiment()
    assert len(online_df) == 1
    assert str(online_df["date"].iloc[0]) == "2026-11-10"
    assert int(online_df["news_volume"].iloc[0]) == 1
    assert cache_path.exists()

    def offline_get(*a, **k):
        raise OSError("Offline")

    monkeypatch.setattr(ingest.requests, "get", offline_get)
    cached_df = ingest.fetch_power_news_sentiment()
    assert len(cached_df) == 1
    assert str(cached_df["date"].iloc[0]) == "2026-11-10"


def test_ingest_monthly_matrix_kwh_to_mwh_scaling():
    rows = [
        ["Weighted average price in January, 2020 at IEX", None, None, None, None],
        ["Unit: Rs/ kWh", None, None, None, None],
        ["Hour", "Slot", "1", "2", "3"],
        [1, "00:00 - 00:15", 3.5, 4.0, np.nan],
        [1, "00:15 - 00:30", 3.5, 4.0, np.nan],
        [2, "01:00 - 01:15", 5.0, 6.0, np.nan],
    ]
    raw = pd.DataFrame(rows)
    parsed = ingest._parse_monthly_matrix_sheet(raw, "unit_test.xlsx [Jan2020]")
    assert parsed is not None
    assert len(parsed) == 4
    by_ts = parsed.set_index("timestamp_ist")["mcp_rs_mwh"]
    assert by_ts.loc[pd.Timestamp("2020-01-01 00:00", tz=TZ)] == pytest.approx(3500.0)
    assert by_ts.loc[pd.Timestamp("2020-01-02 01:00", tz=TZ)] == pytest.approx(6000.0)


def test_trader_agent_unified_contract_and_asymmetric_bands():
    hours = pd.date_range("2026-11-01", periods=24, freq="h", tz=TZ)
    frame = pd.DataFrame({
        T: hours,
        "forecast_origin_ist": hours[0] - pd.Timedelta(hours=13),
        "scenario": "synthetic",
        "reference_rs_mwh": np.full(24, 3000.0),
        "forecast_rs_mwh": [3000.0, 3050.0, 3200.0, 3500.0, 2850.0, 2920.0] + [3000.0] * 18,
        "driver_1": ["mcp_lag_48h"] * 24,
        "impact_1": [120.0] * 24,
        "driver_2": ["temp_mean_5cities_at_origin"] * 24,
        "impact_2": [45.0] * 24,
        "driver_3": ["hour_cos"] * 24,
        "impact_3": [-15.0] * 24,
    })
    out = trader_agent.watchlist(
        frame,
        lower_radius=[100.0] * 24,
        upper_radius=[150.0] * 24,
    )
    required = {"direction", "expected_magnitude", "confidence_tier", "key_drivers", "status", "watchlist_flag"}
    assert required <= set(out.columns)
    assert out.loc[0, "status"] == "No clear signal" and out.loc[0, "direction"] == "No-signal"
    assert out.loc[1, "status"] == "No clear signal" and out.loc[1, "direction"] == "No-signal"
    assert out.loc[2, "status"] == "Watch" and out.loc[2, "direction"] == "Rise" and out.loc[2, "confidence_tier"] == "Medium"
    assert out.loc[3, "status"] == "Watch" and out.loc[3, "direction"] == "Rise" and out.loc[3, "confidence_tier"] == "High"
    assert out.loc[4, "status"] == "Watch" and out.loc[4, "direction"] == "Fall" and out.loc[4, "confidence_tier"] == "High"
    assert out.loc[5, "status"] == "No clear signal" and out.loc[5, "direction"] == "No-signal"
    assert not (out["status"].eq("No clear signal") & out["direction"].isin(["Rise", "Fall"])).any()
    assert "mcp lag 48h (+120)" in out.loc[0, "key_drivers"]

    ind = trader_agent.MarketSignalEngine.indicators(
        pd.DataFrame({T: hours, "latest": np.full(24, 3000.0), "lightgbm": [3010.0, 3200.0] + [3000.0] * 22}),
        "lightgbm",
        min_edge_rs=25.0,
    )
    assert required <= set(ind.columns)
    assert ind.loc[0, "direction"] == "No-signal"
    assert ind.loc[1, "direction"] == "Rise"


def test_desk_agent_directional_routing():
    hours = pd.date_range("2026-11-01", periods=24, freq="h", tz=TZ)
    # Largest absolute move is a -900 FALL at 02:00, while 19:00 has a +300 RISE
    forecasts = np.full(24, 4000.0)
    forecasts[2] = 3100.0
    forecasts[19] = 4300.0
    day = trader_agent.watchlist(
        pd.DataFrame({
            T: hours,
            "forecast_origin_ist": hours[0] - pd.Timedelta(hours=13),
            "scenario": "synthetic",
            "reference_rs_mwh": np.full(24, 4000.0),
            "forecast_rs_mwh": forecasts,
            "driver_1": ["mcp_lag_48h"] * 24,
            "impact_1": [200.0] * 24,
            "driver_2": ["hour_cos"] * 24,
            "impact_2": [50.0] * 24,
            "driver_3": ["cdd_5cities_at_origin"] * 24,
            "impact_3": [30.0] * 24,
        }),
        synthetic_radius=[100.0] * 24,
    )
    tool_rise, msg_rise = desk_agent.answer("why did prices rise?", day)
    assert tool_rise == "Drivers" and msg_rise.startswith("19:00 IST")
    tool_fall, msg_fall = desk_agent.answer("why did prices drop?", day)
    assert tool_fall == "Drivers" and msg_fall.startswith("02:00 IST")

    all_fall = day.assign(forecast_rs_mwh=3500.0)
    _, no_rise_msg = desk_agent.answer("why did prices rise?", all_fall)
    assert "No forecast hour rises" in no_rise_msg


def test_evaluate_slices_and_foundation_detailed_scores():
    hours = pd.date_range("2024-03-01", periods=48, freq="h", tz=TZ)
    df = pd.DataFrame({
        T: hours,
        Y: np.concatenate([[0.0], np.full(47, 4000.0)]),
        "latest": np.full(48, 3900.0),
        "lightgbm": np.full(48, 4050.0),
    })
    summ = evaluate.summary(df)
    assert {"MAE", "RMSE", "MAPE %", "sMAPE %", "Direction %", "Non-flat hours"} <= set(summ.columns)
    slices = evaluate.sliced_summary(df, models=["lightgbm", "latest"])
    assert {"Hour Bucket", "Day Type", "Season", "Volatility (retrospective)"} <= set(slices["Dimension"])
    det = foundation.detailed_scores(df[Y].to_numpy(), df["lightgbm"].to_numpy(), df["latest"].to_numpy())
    assert {"mae", "rmse", "mape_pct", "smape_pct", "direction_pct", "nonflat"} == set(det)
    assert np.isfinite(det["mape_pct"]) and np.isfinite(det["smape_pct"])
