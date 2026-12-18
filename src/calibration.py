"""Freeze hourly error bands on an earlier replay, audit on a later month."""
import hashlib
import json

import numpy as np
import pandas as pd

from src.benchmarks import ROOT, T, TZ, Y, HOUR, direction
from src.forecast import REFERENCES, STUDY, load_model

VERIFICATION = ROOT/"artifacts/verification"
BANDS = STUDY/"error_bands.json"


def fingerprint(case):
    return hashlib.sha256((STUDY/f"{case}.txt").read_bytes()).hexdigest()


def calibrate():
    # Reuse the two frozen models that serve new requests.
    from src.experiments import study_data
    frame, _, _ = study_data()
    sample = frame.loc["2023-09-02":"2024-08-30"]
    if not sample.index.equals(pd.date_range("2023-09-02", periods=364*24, freq="h", tz=TZ)):
        raise ValueError("Calibration requires 364 complete delivery days")
    output = {}
    for case, ref in REFERENCES.items():
        model = load_model(case)
        preds = np.maximum(0, sample[ref] + model.predict(sample[model.feature_name()], num_threads=2))
        errors = (sample[Y] - preds).abs()
        radii = errors.groupby(errors.index.hour).quantile(.80, interpolation="higher")
        if not np.isfinite(radii).all():
            raise ValueError("Invalid historical error bands")
        output[case] = dict(radius=radii.tolist(), model_sha256=fingerprint(case),
                            available_from=(sample.index[-1]+HOUR).isoformat())
    BANDS.write_text(json.dumps(output, indent=2, allow_nan=False))
    return output


def audit(bands):
    verified = json.loads((VERIFICATION/"november_2026.json").read_text())
    report = {}
    for case, info in bands.items():
        if verified[case]["model_sha256"] != info["model_sha256"]:
            raise ValueError("Calibration and validation must use the same model")
        d = pd.read_csv(VERIFICATION/f"{case}.csv")
        stamp = pd.DatetimeIndex(pd.to_datetime(d[T], utc=True)).tz_convert(TZ)
        if not stamp.equals(pd.date_range("2026-11-01", periods=720, tz=TZ, freq="h")):
            raise ValueError("Expected the complete November replay")
        radius = np.asarray(info["radius"])[stamp.hour]
        covered = (d[Y]-d.forecast_rs_mwh).abs() <= radius
        watch = d.change_rs_mwh.abs() > radius
        pct, n = direction(d[Y][watch], d.forecast_rs_mwh[watch], d.reference_rs_mwh[watch])
        report[case] = dict(coverage_pct=100*float(covered.mean()), hours=len(d),
                            watch_hours=int(watch.sum()), nonflat=n, direction_pct=pct if n else None)
    return report


if __name__ == "__main__":
    print(json.dumps(audit(calibrate()), indent=2))
