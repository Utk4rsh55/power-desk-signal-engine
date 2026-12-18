"""Predict one IST delivery day from a user's market history. No target rows required."""
import argparse
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from src.benchmarks import T, TZ, Y, HOUR, ROOT
from src.build_features import add_calendar_and_regime_features, add_origin_safe_features
from src.ingest import CITIES, WEATHER_VARS, _fetch_open_meteo_chunk, add_aggregate_weather_features

WEATHER = [f"{city}_{var}" for city in CITIES for var in WEATHER_VARS]
BIDS = ["purchase_bid_mw", "sell_bid_mw", "mcv_mw"]
STUDY = ROOT / "artifacts/study"
REFERENCES = {"restricted": "mcp_same_hour_latest_known", "published": "published_mcp"}
HEADERS = {"TimeStamp": T, "Purchase Bid (MW)": BIDS[0], "Sell Bid (MW)": BIDS[1],
           "MCV (MW)": BIDS[2], "MCP (Rs/MWh) *": Y, "MCP (Rs/MWh)": Y}


def read_market(file):
    """Read a timestamped table or an IEX Date + Time Block snapshot."""
    name = getattr(file, "name", str(file))
    try:
        if name.lower().endswith(".xlsx"):
            sheet = pd.read_excel(file, header=None)
            header = next((i for i, row in sheet.head(20).iterrows()
                           if {T, "TimeStamp", "Time Block"} & set(row)), None)
            if header is None:
                raise ValueError("Expected a timestamp or Date and Time Block header")
            frame = sheet.iloc[header+1:].copy()
            frame.columns = sheet.iloc[header]
        else:
            frame = pd.read_csv(file)
    except (BadZipFile, UnicodeDecodeError) as exc:
        raise ValueError("Expected an .xlsx workbook or UTF-8 CSV") from exc
    frame.columns = frame.columns.astype(str).str.strip()
    frame = frame.rename(columns=HEADERS)
    if {"Date", "Time Block"} <= set(frame) and T not in frame:
        start = frame["Time Block"].astype(str).str.extract(r"^\s*(\d{1,2}:\d\d)\s*-")[0]
        dates = frame["Date"].ffill()
        frame = frame.loc[start.notna()].copy()
        dates = pd.to_datetime(dates.loc[frame.index], dayfirst=True, format="mixed")
        frame[T] = dates.dt.strftime("%Y-%m-%d") + " " + start.loc[frame.index]
    return frame


def as_ist(values):
    times = pd.DatetimeIndex(pd.to_datetime(values, format="ISO8601", errors="raise"))
    if times.hasnans:
        raise ValueError("A timestamp is missing")
    return times.tz_localize(TZ) if times.tz is None else times.tz_convert(TZ)


def hourly_market(frame, day, case):
    """Require 14 days of history up to the scenario cutoff. Reject partial blocks."""
    if case not in REFERENCES:
        raise ValueError("Unknown market availability scenario")
    required = [Y] + (BIDS if case == "restricted" else [])
    missing = set([T] + required) - set(frame)
    if missing or frame.columns.duplicated().any():
        raise ValueError(f"Check duplicate headers or missing fields {sorted(missing)}")
    start = day - 336*HOUR
    end = day if case == "published" else day - 13*HOUR
    table = frame.set_index(as_ist(frame[T])).sort_index()
    table = table.loc[(table.index >= start) & (table.index < end), required]
    if not table.index.is_unique:
        raise ValueError("Duplicate timestamps in the forecast window. Keep one row per time block.")
    if table.empty:
        raise ValueError(f"No records in the required window. Supply history starting {start:%d %b %Y} "
                         "or select Fetch from IEX.")
    freq = "15min" if (table.index.minute != 0).any() else "h"
    expected = pd.date_range(start, end, freq=freq, inclusive="left")
    if not table.index.equals(expected):
        gaps = expected.difference(table.index)
        detail = f"First missing block {gaps[0]:%d %b %Y %H:%M} IST." if len(gaps) else "Check time alignment."
        raise ValueError(f"Found {len(table)} of {len(expected)} required {freq} records. "
                         f"Need {start:%d %b %Y} through {expected[-1]:%d %b %Y %H:%M} IST. "
                         f"{detail} Select Fetch from IEX or upload the full 14-day range.")
    table = table.apply(pd.to_numeric, errors="coerce")
    if table.isna().any().any() or not np.isfinite(table.to_numpy(dtype=float)).all() or (table < 0).any().any():
        raise ValueError("Prices, bids and volume must be finite and nonnegative")
    hourly = table.resample("h").mean()
    if case == "restricted":
        if (hourly[BIDS[:2]] <= 0).any().any():
            raise ValueError("Positive hourly bids are required for market ratios")
        hourly["bid_ratio"] = hourly.purchase_bid_mw / hourly.sell_bid_mw
        hourly["net_demand_surplus_mw"] = hourly.purchase_bid_mw - hourly.sell_bid_mw
        hourly["clearing_rate"] = hourly.mcv_mw / hourly.purchase_bid_mw
    return hourly


def weather_history(times, online=False):
    """Read the local historical cache. Only request public city coordinates and dates."""
    path = ROOT / "data/raw/weather_open_meteo_cache.parquet"
    cache = pd.read_parquet(path).set_index(T) if path.exists() else pd.DataFrame()
    has_cache = set(WEATHER) <= set(cache)
    cached_slice = cache.reindex(times)[WEATHER] if has_cache else pd.DataFrame(index=times, columns=WEATHER)
    if has_cache and not cached_slice.isna().any().any():
        return cached_slice.reset_index()
    if not online:
        raise ValueError("Missing weather. Include the 25 weather columns or enable Open-Meteo.")
    recent = times[0].date() >= (pd.Timestamp.now(tz=TZ) - 90*24*HOUR).date()
    url = ("https://api.open-meteo.com/v1/forecast" if recent
           else "https://archive-api.open-meteo.com/v1/archive")
    params = dict(latitude=",".join(str(x) for x, _ in CITIES.values()),
                  longitude=",".join(str(y) for _, y in CITIES.values()),
                  start_date=str(times[0].date()), end_date=str(times[-1].date()),
                  hourly=",".join(WEATHER_VARS), timezone=TZ)
    fetched = _fetch_open_meteo_chunk(url, params, list(CITIES))
    if fetched.empty or not set([T] + WEATHER) <= set(fetched):
        raise ValueError("Open-Meteo returned incomplete hourly weather")
    merged = fetched.set_index(T)[WEATHER]
    if has_cache:
        merged = merged.combine_first(cached_slice)
    return merged.reindex(times).rename_axis(T).reset_index()


def future_features(frame, delivery, case="restricted", online=False):
    day = as_ist([delivery])[0]
    if day != day.normalize():
        raise ValueError("Delivery must be a calendar date in IST")
    market = hourly_market(frame, day, case)
    origin = day - 13*HOUR
    if origin > pd.Timestamp.now(tz=TZ):
        raise ValueError(f"Wait until the forecast cutoff {origin} or choose an earlier date")
    # The full-curve scenario extends MCP only. Never extend weather or market volumes.
    times = pd.date_range(market.index[0], origin, freq="h", inclusive="left", name=T)
    if set(WEATHER) <= set(frame):
        weather = frame
    else:
        weather = weather_history(times, online)
    if not set([T] + WEATHER) <= set(weather):
        raise ValueError("Expected complete hourly weather for all five cities")
    w = weather.set_index(as_ist(weather[T]))[WEATHER]
    w = w.loc[(w.index >= times[0]) & (w.index < origin)]
    if not w.index.is_unique or not w.index.isin(times).all():
        raise ValueError("Supply exactly one weather row per hour or use a market-only upload")
    w = w.reindex(times).apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(w.to_numpy(dtype=float)).all():
        raise ValueError("Missing or invalid weather in the 14-day input window")
    idx = pd.date_range(times[0], day+23*HOUR, freq="h", name=T)
    grid = market.reindex(idx).join(add_aggregate_weather_features(w)).reset_index()
    features = add_calendar_and_regime_features(add_origin_safe_features(grid)).tail(24).copy()
    if case == "published":
        features["published_mcp"] = market[Y].iloc[-24:].to_numpy()
    return features.drop(columns=[Y]).reset_index(drop=True)


def load_model(case):
    import lightgbm as lgb
    if case not in REFERENCES:
        raise ValueError("Unknown forecast scenario")
    path = STUDY / f"{case}.txt"
    if not path.is_file():
        raise ValueError("Run python -m src.experiments to build the two forecast models")
    return lgb.Booster(model_str=path.read_text(encoding="utf-8"))


def forecast(frame, delivery, case="restricted", online=False, *, model=None, explain=False):
    x = future_features(frame, delivery, case, online)
    if model is None:
        model = load_model(case)
    if ("published_mcp" in model.feature_name()) != (case == "published"):
        raise ValueError("Model and forecast scenario do not match")
    inputs = x[model.feature_name()]
    if not np.isfinite(inputs.to_numpy()).all():
        raise ValueError("Incomplete forecast features")
    ref = x[REFERENCES[case]]
    prices = np.maximum(0, ref.to_numpy() + model.predict(inputs, num_threads=2))
    if not np.isfinite(prices).all():
        raise ValueError("Invalid model output")
    result = x[[T, "forecast_origin_ist"]].assign(
        scenario=case, reference_rs_mwh=ref, forecast_rs_mwh=prices, change_rs_mwh=prices-ref)
    if explain:
        # Native TreeSHAP explains the raw adjustment, before the zero price floor.
        from src.experiments import groups
        contrib = model.predict(inputs, pred_contrib=True, num_threads=2)
        result["base_adjustment"] = contrib[:, -1]
        feature_groups = groups(inputs.columns)
        for key, name in (("M", "market"), ("W", "weather")):
            columns = [c for c in feature_groups[key] if c != "published_mcp"]
            if columns:
                result[f"{name}_impact"] = contrib[:, inputs.columns.get_indexer(columns)].sum(axis=1)
        for rank, indices in enumerate(np.argsort(-np.abs(contrib[:, :-1]), axis=1).T[:3], 1):
            result[f"driver_{rank}"] = inputs.columns.to_numpy()[indices]
            result[f"impact_{rank}"] = contrib[np.arange(len(inputs)), indices]
        result["other_impacts"] = contrib[:, :-1].sum(axis=1) - result[
            ["impact_1", "impact_2", "impact_3"]].sum(axis=1)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("delivery", help="YYYY-MM-DD (IST)")
    parser.add_argument("--case", choices=REFERENCES, default="restricted")
    parser.add_argument("--online", action="store_true", help="Allow Open-Meteo if cache is incomplete")
    args = parser.parse_args()
    result = forecast(read_market(args.market), args.delivery, args.case, args.online)
    print(result.to_csv(index=False, lineterminator="\n"), end="")
