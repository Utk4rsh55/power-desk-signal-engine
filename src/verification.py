"""Append-only forecast log. Actuals are obtained separately, never used as inputs."""
from contextlib import contextmanager
from io import BytesIO
import sqlite3

import numpy as np
import pandas as pd

from src.benchmarks import ROOT, T, TZ, direction
from src.calibration import fingerprint
from src.market_feed import fetch_actuals

DB = ROOT/"artifacts/desk/forecasts.sqlite3"
PRICE = "forecast_rs_mwh"
REF = "reference_rs_mwh"
ACTUAL = "actual_rs_mwh"


@contextmanager
def database():
    DB.parent.mkdir(exist_ok=True, parents=True)
    conn = sqlite3.connect(DB, timeout=10)
    try:
        with conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY, delivery TEXT, scenario TEXT, source TEXT,
                created TEXT, model TEXT, forecast BLOB NOT NULL,
                checked TEXT, actuals BLOB)""")
            yield conn
    finally:
        conn.close()


def validate(day):
    idx = pd.DatetimeIndex(day[T]).tz_convert(TZ)
    if len(idx) != 24 or not idx.equals(pd.date_range(idx[0].normalize(), periods=24, freq="h")):
        raise ValueError("Expected a complete 24-hour delivery day in IST.")
    if not np.isfinite(day[[PRICE, REF]].to_numpy()).all():
        raise ValueError("Missing or invalid price.")
    return idx


def save(day, created, source, model_hash=None):
    idx = validate(day)
    case = day.scenario.iloc[0]
    if case not in ("restricted", "published") or not day.scenario.eq(case).all() or ACTUAL in day:
        raise ValueError("Only unscored market forecasts can be saved.")
    stamp = pd.Timestamp(created).tz_convert(TZ)
    digest = model_hash or fingerprint(case)
    with database() as conn:
        return conn.execute("""INSERT INTO runs(delivery,scenario,source,created,model,forecast)
            VALUES(?,?,?,?,?,?)""", (str(idx[0].date()), case, source, stamp.isoformat(),
                                     digest, day.to_parquet(index=False))).lastrowid


def history():
    with database() as conn:
        return pd.read_sql_query("""SELECT id,delivery,scenario,source,created,model,checked
                                    FROM runs ORDER BY id DESC""", conn)


def load(run_id):
    with database() as conn:
        row = conn.execute("SELECT forecast,actuals FROM runs WHERE id=?", (int(run_id),)).fetchone()
    if row is None:
        raise ValueError("Saved run not found.")
    day = pd.read_parquet(BytesIO(row[0]))
    validate(day)
    if row[1] is not None:
        day = compare(day, pd.read_parquet(BytesIO(row[1])).set_index(T)[ACTUAL])
    return day


def compare(day, actual):
    idx = validate(day)
    if not actual.index.equals(idx) or not np.isfinite(actual.to_numpy()).all() or (actual < 0).any():
        raise ValueError("Actual prices must match all 24 delivery hours exactly.")
    scored = day.copy()
    scored[ACTUAL] = actual.to_numpy()
    scored["model_error"] = (scored[PRICE] - scored[ACTUAL]).abs()
    scored["reference_error"] = (scored[REF] - scored[ACTUAL]).abs()
    return scored


def verify(run_id):
    """One write per run, even if two clients check simultaneously."""
    day = load(run_id)
    if ACTUAL not in day:
        prices = fetch_actuals(day[T].iloc[0].date())
        compare(day, prices)
        payload = prices.rename(ACTUAL).rename_axis(T).reset_index().to_parquet(index=False)
        with database() as conn:
            conn.execute("UPDATE runs SET checked=?, actuals=? WHERE id=? AND actuals IS NULL",
                         (pd.Timestamp.now(tz=TZ).isoformat(), payload, int(run_id)))
        day = load(run_id)
    return day


def score(day):
    y, p, ref = day[ACTUAL], day[PRICE], day[REF]
    err = (p-y).abs()
    mae, base = err.mean(), (ref-y).abs().mean()
    valid = y.abs() >= 1
    pct, n = direction(y, p, ref)
    return {"MAE":mae, "Reference MAE":base, "Gain %":100*(1-mae/base) if base else np.nan,
            "RMSE":np.sqrt((err**2).mean()), "MAPE %":100*(err[valid]/y[valid].abs()).mean(),
            "Direction %":pct, "Non-flat hours":n, "Hours won":int((err < (ref-y).abs()).sum())}


def monthly(runs, selected):
    """One earliest run per delivery per scenario, source and model. Never cherry-pick reruns."""
    peers = runs[(runs.scenario==selected.scenario) & (runs.model==selected.model)
                 & (runs.source==selected.source)].sort_values("id").drop_duplicates("delivery")
    data = []
    for month, group in peers.groupby(peers.delivery.str[:7]):
        verified = group[group.checked.notna()]
        item = {"Month":month, "Scored days":len(verified), "Pending days":len(group)-len(verified)}
        if len(verified):
            item.update(score(pd.concat([load(i) for i in verified.id], ignore_index=True)))
        data.append(item)
    return pd.DataFrame(data)
