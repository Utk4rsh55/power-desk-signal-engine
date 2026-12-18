"""Audit chronological training, replay, signal thresholds and model explanations."""
import json

import numpy as np
import pandas as pd
import pytest

from src import evaluate, experiments
from src.benchmarks import T, Y, TZ, HOUR, audit_replay
from src.forecast import STUDY, load_model, REFERENCES
from src.trader_agent import watchlist


@pytest.fixture(scope="module")
def replay():
    return evaluate.historical_replay()


def test_fold_separation():
    df, cols, folds = experiments.study_data()
    assert len(cols)==146 and Y not in cols and "published_mcp" not in cols
    assert len(folds)==4
    last = None
    for f in folds:
        train, valid = experiments.fold_frames(df, f)
        assert len(valid)==180*24 and train.index.max()+HOUR < valid.forecast_origin_ist.min()
        assert valid.index.min() - train.index.max() == 122*24*HOUR+HOUR
        if last is not None:
            assert last+HOUR == valid.index.min()
        last = valid.index.max()
    assert last < pd.Timestamp("2023-09-02",tz=TZ)


def test_frozen_feature_choices():
    d = pd.read_csv(STUDY/"ablation.csv")
    result = json.loads((STUDY/"results.json").read_text())
    for case in REFERENCES:
        scores = d[d["case"]==case].pivot(index="subset",columns="fold",values="mae")
        assert scores.shape == (6,4) and np.isfinite(scores).all().all()
        assert result[case]["features"] == scores.mean(axis=1).idxmin()
        assert result[case]["validation_mae"] == pytest.approx(scores.mean(axis=1).min())
        assert load_model(case).num_feature() == result[case]["inputs"]


def test_tree_explanation_parity(replay):
    df, shap = replay
    assert len(df)==8760 and shap.index.equals(pd.DatetimeIndex(df[T]))
    np.testing.assert_allclose(df.lightgbm, df.latest+shap.sum(axis=1).to_numpy(),atol=1e-6)
    scores = evaluate.summary(df)
    assert scores.loc["LightGBM","MAE"] == pytest.approx(654.063685)
    assert scores.loc["LightGBM","Non-flat hours"] == 7579


@pytest.mark.parametrize("bad",[np.nan,np.inf,-np.inf])
def test_invalid_predictions(replay,bad):
    df, _ = replay
    broken = df.copy()
    broken.loc[0,"lightgbm"] = bad
    prices = pd.read_parquet(evaluate.DATA/"market_hourly.parquet",columns=[T,Y]).set_index(T)[Y]
    with pytest.raises(ValueError):
        audit_replay(broken, prices)


def test_cutoff_integrity(replay):
    df, _ = replay
    broken = df.copy()
    broken.loc[0,"forecast_origin_ist"] += HOUR
    prices = pd.read_parquet(evaluate.DATA/"market_hourly.parquet",columns=[T,Y]).set_index(T)[Y]
    with pytest.raises(ValueError):
        audit_replay(broken, prices)


def test_watch_thresholds():
    hours = pd.date_range("2026-01-01",periods=24,freq="h",tz=TZ)
    d = pd.DataFrame({T:hours,"reference_rs_mwh":100,"scenario":"synthetic",
                      "forecast_rs_mwh":[100,110,111,89]*6})
    out = watchlist(d,synthetic_radius=[10]*24)
    assert out.status.tolist()==["No clear signal","No clear signal","Watch","Watch"]*6
    assert out.direction.tolist()==["No-signal","No-signal","Rise","Fall"]*6
    assert out.confidence_tier.tolist()==["Low","Low","Medium","Medium"]*6
    assert out.watchlist_flag.tolist()==[False,False,True,True]*6
    np.testing.assert_allclose(out.expected_magnitude,[0,10,11,11]*6)
    uncal = watchlist(d)
    assert (uncal.status=="Uncalibrated").all()
    assert uncal.direction.tolist()==["No-signal","Rise","Rise","Fall"]*6


def test_changed_model_invalidates_benchmark(monkeypatch):
    if not (evaluate.FOUNDATION/"comparison.json").exists():
        pytest.skip("Optional pretrained comparison is absent")
    monkeypatch.setattr(evaluate, "fingerprint", lambda case: "changed")
    with pytest.raises(ValueError, match="model has changed"):
        evaluate.november_replay()
