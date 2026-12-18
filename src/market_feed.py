"""Opt-in public sources for a single delivery day. No upload contents leave the app."""
import feedparser
import numpy as np
import pandas as pd
import requests
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.forecast import HOUR, T, TZ, as_ist
from src.validate_recent import SOURCE, read_snapshot


def fetch_market(delivery):
    day = as_ist([delivery])[0]
    if day - 13*HOUR > pd.Timestamp.now(tz=TZ):
        raise ValueError("Choose a delivery day whose previous-day 11:00 IST cutoff has passed.")
    start = day - 336*HOUR
    return _report(start, day).rename_axis(T).reset_index()


def fetch_actuals(delivery):
    """Independent day-ahead clearing prices. Never pass this frame to forecast()."""
    day = as_ist([delivery])[0].normalize()
    return _report(day, day + 24*HOUR)["mcp_rs_mwh"].resample("h").mean().rename("actual_rs_mwh")


def _report(start, day):
    params = dict(dp="SELECT_RANGE", fromDate=start.strftime("%d-%m-%Y"),
                  toDate=(day-24*HOUR).strftime("%d-%m-%Y"),
                  interval="ONE_FOURTH_HOUR", showGraph="false")
    try:
        response = requests.get(SOURCE, params=params, timeout=45)
        response.raise_for_status()
        blocks = read_snapshot(response.content.decode("utf8")).sort_index()
    except (requests.RequestException, KeyError, ValueError, AttributeError, TypeError) as exc:
        raise ValueError("IEX did not return a readable DAM report. Retry or upload CSV/XLSX.") from exc
    expected = pd.date_range(start, day, inclusive="left", freq="15min")
    if (not blocks.index.equals(expected) or not np.isfinite(blocks.to_numpy()).all()
            or (blocks < 0).any().any()):
        raise ValueError(f"IEX returned {len(blocks)} rows. Expected {len(expected):,} complete quarter-hours "
                         f"from {start:%d %b} to {day-24*HOUR:%d %b}. Try again later.")
    return blocks


def news_context(origin):
    """Only timestamped headlines before the forecast cutoff. Context, never a price input."""
    cutoff = pd.Timestamp(origin).tz_convert(TZ)
    query = '("Indian Energy Exchange" OR "India power demand" OR "India electricity prices")'
    params = dict(q=query + f" after:{cutoff-72*HOUR:%Y-%m-%d} before:{cutoff+24*HOUR:%Y-%m-%d}",
                  gl="IN", hl="en-IN", ceid="IN:en")
    response = requests.get("https://news.google.com/rss/search", params=params, timeout=10)
    response.raise_for_status()
    analyzer = SentimentIntensityAnalyzer()
    items = {}
    for entry in feedparser.parse(response.content).entries:
        title = " ".join(entry.get("title", "").split())
        stamp = pd.to_datetime(entry.get("published"), utc=True, errors="coerce")
        if not title or pd.isna(stamp) or not cutoff-48*HOUR <= stamp < cutoff:
            continue
        items[title.casefold()] = dict(headline=title, published_ist=stamp.tz_convert(TZ),
                                      sentiment=analyzer.polarity_scores(title)["compound"])
    return sorted(items.values(), key=lambda row: row["published_ist"], reverse=True)
