"""Reproducible feature study on the frozen splits. Writes only artifacts/study/."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.train_models import NON_FEATURE_COLS, validation_folds
from src.benchmarks import ROOT, T, Y, HOUR, price_references, direction

A = ROOT / "artifacts"
STUDY = A / "study"
DATA = ROOT / "data/processed"
CALENDAR = set("month day hour day_of_week day_of_year week_of_year quarter is_weekend "
               "is_india_holiday hour_sin hour_cos dow_sin dow_cos doy_sin doy_cos "
               "is_holiday_or_weekend season_code is_morning_ramp is_solar_midday "
               "is_evening_peak is_off_peak".split())
MARKET = ("purchase_bid_", "sell_bid_", "mcv_", "bid_ratio_", "net_demand_", "clearing_rate_")
# Fixed before the comparison. Fit the median adjustment to a same-hour reference.
PARAMS = dict(objective="regression_l1", n_estimators=140, learning_rate=.04,
              num_leaves=20, min_child_samples=50, n_jobs=4, random_state=42,
              deterministic=True, force_col_wise=True, verbosity=-1)


def groups(columns):
    result = {"P": [], "C": [], "M": [], "W": []}
    for c in columns:
        if c.startswith("mcp_"):
            key = "P"
        elif c in CALENDAR:
            key = "C"
        elif c.startswith(MARKET):
            key = "M"
        elif "news" in c:
            continue  # no coverage during this experiment
        else:
            key = "W"
        result[key].append(c)
    return result


def study_data():
    df = pd.read_parquet(DATA / "market_features.parquet").set_index(T).sort_index()
    prices = pd.read_parquet(DATA / "market_hourly.parquet", columns=[T, Y]).set_index(T)[Y]
    refs = price_references(prices, df.index)
    np.testing.assert_allclose(df["mcp_same_hour_latest_known"], refs.latest)
    np.testing.assert_allclose(df[Y], prices.reindex(df.index))
    columns = [c for c in df if c not in NON_FEATURE_COLS]
    df["published_mcp"] = refs.prev_day
    return df, columns, validation_folds()


def fit_adjustment(train, cols, ref):
    # Fit the constant filter independently in each fold.
    active = [c for c in cols if train[c].nunique() > 1]
    model = lgb.LGBMRegressor(**PARAMS)
    model.fit(train[active], train[Y] - train[ref])
    return model


def adjusted(model, frame, ref):
    return np.maximum(0, frame[ref].to_numpy() + model.predict(frame[model.feature_name_]))


def fold_frames(df, fold):
    tr = df.loc[slice(*fold["inner_train_range"].split(" -> "))]
    ev = df.loc[slice(*fold["eval_range"].split(" -> "))]
    if len(ev) != fold["n_eval_rows"] or len(tr) != fold["n_train_rows"]:
        raise ValueError("Unexpected number of rows in chronological split")
    if tr.index.max() + HOUR >= ev.forecast_origin_ist.min():
        raise ValueError("Training overlaps forecast origin")
    return tr, ev


def ablate():
    df, columns, folds = study_data()
    g = groups(columns)
    rows = []
    for fold in folds:
        train, valid = fold_frames(df, fold)
        for case in ("restricted", "published"):
            ref = "published_mcp" if case == "published" else "mcp_same_hour_latest_known"
            for subset in ("baseline", "P", "PC", "PCW", "PCM", "PCMW"):
                if subset == "baseline":
                    p, count = valid[ref].to_numpy(), 0
                else:
                    cols = [c for group in subset for c in g[group]]
                    if case == "published":
                        cols.append(ref)
                    model = fit_adjustment(train, cols, ref)
                    count = len(model.feature_name_)
                    p = adjusted(model, valid, ref)
                err = p - valid[Y].to_numpy()
                rows.append(dict(case=case, subset=subset, fold=fold["fold"], inputs=count,
                                 mae=np.abs(err).mean(), rmse=np.sqrt(np.mean(err**2)),
                                 bias=err.mean(), n=len(valid)))
        print("Completed fold", fold["fold"], flush=True)
    results = pd.DataFrame(rows)
    STUDY.mkdir(parents=True, exist_ok=True)
    results.to_csv(STUDY / "ablation.csv", index=False)
    print(results.groupby(["case","subset"], sort=False)[["inputs","mae","rmse","bias"]].mean().round(2))
    return results


def evaluate_study(results):
    """Exploratory replay on a previously inspected test year. No test-based reselection."""
    df, columns, folds = study_data()
    train, test = df.loc[:"2023-08-31"], df.loc["2023-09-02":"2024-08-31"]
    if len(test) != 8760 or train.index.max()+HOUR >= test.forecast_origin_ist.min():
        raise ValueError("Check final evaluation boundary")
    g = groups(columns)
    report = {}
    for case, ref in [("restricted", "mcp_same_hour_latest_known"), ("published", "published_mcp")]:
        scores = results.loc[results["case"] == case].pivot(index="subset", columns="fold", values="mae")
        if scores.isna().any().any() or scores.shape != (6, len(folds)):
            raise ValueError("Incomplete feature comparison")
        winner = scores.mean(axis=1).idxmin()
        if winner == "baseline":
            raise ValueError("No improvement over persistence. Review before exporting.")
        cols = [c for group in winner for c in g[group]]
        if case == "published":
            cols.append(ref)
        model = fit_adjustment(train, cols, ref)
        p = adjusted(model, test, ref)
        model.booster_.save_model(str(STUDY / f"{case}.txt"))
        error = p-test[Y]
        base = test[ref]-test[Y]
        score, moves = direction(test[Y], p, test[ref])
        report[case] = dict(features=winner, inputs=len(model.feature_name_),
                            validation_mae=scores.loc[winner].mean(),
                            reference=ref, baseline_mae=base.abs().mean(),
                            mae=error.abs().mean(), rmse=np.sqrt((error**2).mean()),
                            direction=score, nonflat=moves, bias=error.mean(),
                            months_better=int((error.abs().resample("MS").mean()
                                               < base.abs().resample("MS").mean()).sum()))
    print(json.dumps(report, indent=2), flush=True)
    (STUDY / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    evaluate_study(ablate())
