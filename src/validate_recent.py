"""Independent November 2026 replay of the two frozen day-ahead forecasters."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import requests

from src.benchmarks import HOUR, ROOT, T, TZ, Y, direction, price_references
from src.forecast import BIDS, REFERENCES, STUDY, WEATHER, forecast, load_model, weather_history

SOURCE = "https://www.iexindia.com/market-data/day-ahead-market/market-snapshot"
REPORTS = {"oct26.html": ("18-10-2026", "31-10-2026"), "nov26.html": ("01-11-2026", "30-11-2026")}
CACHE = ROOT / "data/verification"
START = pd.Timestamp("2026-11-01", tz=TZ)
END = pd.Timestamp("2026-12-01", tz=TZ)
SLOTS = pd.date_range(START - 336*HOUR, END, inclusive="left", freq="h", name=T)


def read_snapshot(page):
    """Read the public table's JSON data, without executing scripts or using summary rows."""
    decoder = json.JSONDecoder()
    chunks = page.split("self.__next_f.push([1,")[1:]
    text = "".join(decoder.raw_decode(chunk)[0] for chunk in chunks)
    marker = '"reportData":{"records":'
    if text.count(marker) != 1 or '"product":"day-ahead-market"' not in text:
        raise ValueError("Unrecognized IEX DAM snapshot. Check the source layout.")
    rows, _ = decoder.raw_decode(text.split(marker)[1])
    frame = pd.DataFrame(rows).rename(columns=dict(zip(["purchase_bid","sell_bid","mcv","mcp"], BIDS+[Y])))
    start = frame.period.str.split(" - ").str[0]
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.date + " " + start,
                                                format="%d-%m-%Y %H:%M")).tz_localize(TZ)
    ends = (frame.index + pd.Timedelta(minutes=15)).strftime("%H:%M")
    expected = frame.index.strftime("%H:%M") + " - " + np.where(ends == "00:00", "24:00", ends)
    if not (expected == frame.period).all():
        raise ValueError("Invalid time block in the DAM report")
    return frame[BIDS+[Y]].apply(pd.to_numeric)


def inputs(download=False):
    CACHE.mkdir(exist_ok=True, parents=True)
    tables = []
    for name, (first, last) in REPORTS.items():
        path = CACHE / name
        if download and not path.exists():
            resp = requests.get(SOURCE, params=dict(dp="SELECT_RANGE", fromDate=first, toDate=last,
                                interval="ONE_FOURTH_HOUR", showGraph="false"), timeout=90)
            resp.raise_for_status()
            read_snapshot(resp.content.decode("utf-8"))
            path.write_bytes(resp.content)
        tables.append(read_snapshot(path.read_text(encoding="utf-8")))
    blocks = pd.concat(tables).sort_index()
    wanted = pd.date_range(SLOTS[0], END, inclusive="left", freq="15min")
    if (not blocks.index.equals(wanted) or not np.isfinite(blocks.to_numpy()).all()
            or (blocks < 0).any().any()):
        raise ValueError("Expected a complete, unique series of 4,224 valid quarter hours")
    weather_path = CACHE / "weather.parquet"
    if download and not weather_path.exists():
        w = weather_history(SLOTS, online=True).set_index(T).loc[SLOTS, WEATHER]
        if not np.isfinite(w.to_numpy()).all():
            raise ValueError("Incomplete weather")
        w.reset_index().to_parquet(weather_path, index=False)
    weather = pd.read_parquet(weather_path).set_index(T)
    if not weather.index.equals(SLOTS) or not np.isfinite(weather[WEATHER].to_numpy()).all():
        raise ValueError("Expected complete hourly weather")
    return blocks.resample("h").mean().rename_axis(T).join(weather[WEATHER])


def replay(frame, case):
    """Produce each day from earlier dates only. Attach targets after all predictions."""
    model = load_model(case)
    forecasts = []
    for day in pd.date_range(START, END, inclusive="left", freq="D"):
        stop = day if case == "published" else day - 13*HOUR
        history = frame.loc[day - 336*HOUR:stop-HOUR].copy()
        if case == "published":
            history.loc[day - 13*HOUR:, BIDS+WEATHER] = np.nan
        forecasts.append(forecast(history.reset_index(), day, case, model=model))
    result = pd.concat(forecasts).set_index(T)
    if not result.index.equals(SLOTS[336:]):
        raise ValueError("Unexpected evaluation hours")
    refs = price_references(frame[Y], result.index)
    np.testing.assert_allclose(result.reference_rs_mwh, refs["prev_day" if case=="published" else "latest"])
    result[Y] = frame.loc[result.index, Y]
    return result


def metrics(result):
    error = result.forecast_rs_mwh - result[Y]
    base_error = result.reference_rs_mwh - result[Y]
    mae, baseline = error.abs().mean(), base_error.abs().mean()
    pct, n = direction(result[Y], result.forecast_rs_mwh, result.reference_rs_mwh)
    return dict(hours=len(result), mae=mae, baseline_mae=baseline,
                gain_pct=100*(1-mae/baseline) if baseline else None,
                rmse=np.sqrt((error**2).mean()), bias=error.mean(),
                direction_pct=pct if n else None, nonflat=n,
                days_better=int((error.abs().resample("D").mean() < base_error.abs().resample("D").mean()).sum()))


def main(download):
    frame = inputs(download)
    output = ROOT / "artifacts/verification"
    output.mkdir(exist_ok=True, parents=True)
    results = {}
    for case in REFERENCES:
        predictions = replay(frame, case)
        predictions.to_csv(output / f"{case}.csv")
        results[case] = metrics(predictions)
        results[case]["model_sha256"] = hashlib.sha256((STUDY / f"{case}.txt").read_bytes()).hexdigest()
    report = json.dumps(results, allow_nan=False, indent=2)
    (output / "november_2026.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing IEX and Open-Meteo inputs")
    main(parser.parse_args().download)
