"""Integration checks for the saved independent validation bundle."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.validate_recent import (CACHE, REFERENCES, ROOT, SLOTS, START, STUDY,
                                 T, TZ, Y, inputs, metrics, price_references)


@pytest.mark.parametrize("case", list(REFERENCES))
def test_frozen_november_scores(case):
    output = ROOT / "artifacts/verification"
    if not CACHE.exists() and not output.exists():
        pytest.skip("Optional November inputs are absent. See the November replay section in README.md")
    source = inputs()
    assert source.index.equals(SLOTS)
    pred = pd.read_csv(output / f"{case}.csv")
    pred[T] = pd.to_datetime(pred[T], utc=True).dt.tz_convert(TZ)
    pred = pred.set_index(T)
    assert pred.index.equals(SLOTS[SLOTS>=START])
    assert pred.scenario.eq(case).all() and len(pred)==720
    np.testing.assert_allclose(pred[Y], source.loc[pred.index,Y])
    refs = price_references(source[Y], pred.index)
    np.testing.assert_allclose(pred.reference_rs_mwh, refs["latest" if case=="restricted" else "prev_day"])
    report = json.loads((output/"november_2026.json").read_text())[case]
    assert report["model_sha256"] == hashlib.sha256((STUDY / f"{case}.txt").read_bytes()).hexdigest()
    for key, value in metrics(pred).items():
        assert value == pytest.approx(report[key])
