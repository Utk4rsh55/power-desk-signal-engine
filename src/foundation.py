"""Compare frozen models on identical November delivery hours. No substitute backends.

Benchmark fairness & architecture caveats:
    - LightGBM (`restricted.txt`) is supervised-trained on 2018-01..2023-08 IEX data
      with 138 market/weather/calendar features predicting residual adjustments.
    - TimesFM 2.5 (`google/timesfm-2.5-200m-pytorch`) runs strictly zero-shot
      univariate on 323 hours (~13.5 days) of MCP history with zero calendar,
      weather, or bid covariates (it is NOT given matching exogenous inputs).
    - Kronos-mini (`NeoQuasar/Kronos-mini`) is a financial candlestick (OHLCV)
      foundation model probed here by synthesizing hourly OHLC bars from four
      15-minute MCP blocks and averaging OHLC4; treat it as an exploratory
      cross-domain architecture probe rather than a peer IEX electricity baseline.
"""
import argparse
import hashlib
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from src.benchmarks import ROOT, T, Y, HOUR, TZ, direction, price_references
from src.forecast import STUDY
from src.validate_recent import CACHE, REPORTS, SLOTS, START, END, read_snapshot

BASE = ROOT / "artifacts/foundation"
REV = "67b630e67f6a18c9e9be918d9b4337c960db1e9a"
WEIGHTS = {
    "NeoQuasar/Kronos-mini": ("f4e68697d9d5aed55cef5c96aabc3376bcad9f81",
        "a7d5f37e2e9fbd9891f7d7d4f72574512dd1f704fee14223e0a8cd0fbf54197c"),
    "NeoQuasar/Kronos-Tokenizer-2k": ("26966d0035065a0cae0ebad7af8ece35bc1fb51c",
        "b97ec46b3b72160509e289183eaf7bdf5f0dac5bb9b49522f6d46638a99a8717"),
    "google/timesfm-2.5-200m-pytorch": ("1d952420fba87f3c6dee4f240de0f1a0fbc790e3",
        "2f776efe6245e42b24bc4153ffdf61810140210e4bd3b01fb21f7aa779ab6ce8"),
}


def setup(download):
    source = BASE / "Kronos"
    if download and not source.exists():
        subprocess.run(["git", "clone", "--no-checkout", "https://github.com/shiyu-coder/Kronos.git",
                        str(source)], check=True)
        subprocess.run(["git", "-C", str(source), "checkout", "--detach", REV], check=True)
    # A local installation is required. Never silently substitute another forecaster.
    for repo, (revision, checksum) in WEIGHTS.items():
        folder = BASE / repo.split("/")[1]
        if download:
            from huggingface_hub import snapshot_download
            snapshot_download(repo, revision=revision, local_dir=folder,
                              allow_patterns=["config.json", "model.safetensors"])
            with (folder / "model.safetensors").open("rb") as fh:
                if hashlib.file_digest(fh, "sha256").hexdigest() != checksum:
                    raise ValueError(f"Checksum mismatch for {repo}")
        if not (folder/"model.safetensors").is_file():
            raise FileNotFoundError(f"Missing {repo}. Use --download to install the benchmark.")
    if not (source/"model/kronos.py").is_file():
        raise FileNotFoundError("Missing Kronos source. Use --download to install it.")
    sys.path.insert(0, str(source))


def windows():
    blocks = pd.concat([read_snapshot((CACHE / path).read_text(encoding="utf8"))
                        for path in REPORTS]).sort_index()
    expected = pd.date_range(SLOTS[0], END, freq="15min", inclusive="left")
    if not blocks.index.equals(expected) or not np.isfinite(blocks.to_numpy()).all():
        raise ValueError("Incomplete or duplicate IEX blocks")
    bars = blocks[Y].resample("h").ohlc()
    bars["volume"] = blocks.mcv_mw.resample("h").mean()
    bars["amount"] = (blocks.mcv_mw * blocks[Y]).resample("h").mean()
    prices = blocks[Y].resample("h").mean()
    days = pd.date_range(START, END, freq="D", inclusive="left")
    # Last observable hour starts at 10:00 the day before delivery.
    past = [pd.date_range(day-336*HOUR, periods=323, freq="h") for day in days]
    return prices, [bars.loc[t] for t in past]


def kronos(history):
    from model import Kronos, KronosPredictor, KronosTokenizer
    net = Kronos.from_pretrained(str(BASE/"Kronos-mini"), local_files_only=True).eval()
    tokenizer = KronosTokenizer.from_pretrained(str(BASE/"Kronos-Tokenizer-2k"), local_files_only=True).eval()
    predictor = KronosPredictor(net, tokenizer, device="cpu", max_context=512)
    output = []
    for start in range(0, len(history), 5):
        batch = history[start:start+5]
        x = [pd.Series(df.index) for df in batch]
        y = [pd.Series(pd.date_range(df.index[-1]+HOUR, periods=37, freq="h")) for df in batch]
        preds = predictor.predict_batch(batch, x, y, pred_len=37, sample_count=3, verbose=False)
        # Hourly DAM is a four-block average. OHLC4 is an explicit approximation.
        output.extend(p[["open","high","low","close"]].mean(axis=1).to_numpy()[13:] for p in preds)
    return np.maximum(0, np.concatenate(output))


def timesfm_prices(contexts):
    import torch
    import timesfm
    from safetensors.torch import load_file
    # Memory-map the weights once on CPU instead of allocating a second 925 MB copy.
    with torch.device("meta"):
        model = timesfm.TimesFM_2p5_200M_torch(torch_compile=False)
    weights = load_file(str(BASE/"timesfm-2.5-200m-pytorch/model.safetensors"), device="cpu")
    model.model.load_state_dict(weights, strict=True, assign=True)
    model.model.device = torch.device("cpu")
    model.model.device_count = 1
    model.model.eval()
    model.compile(timesfm.ForecastConfig(max_context=512, max_horizon=128, normalize_inputs=True,
                  per_core_batch_size=len(contexts), force_flip_invariance=False, infer_is_positive=True))
    points, _ = model.forecast(horizon=37, inputs=contexts)
    return np.maximum(0, np.asarray(points)[:, 13:37].reshape(-1))


def scores(actual, predictions, ref):
    if len(predictions) != len(actual) or not np.isfinite(predictions).all():
        raise ValueError("Incomplete forecast")
    err = predictions - actual
    pct, moves = direction(actual, predictions, ref)
    return dict(mae=float(np.abs(err).mean()), rmse=float(np.sqrt(np.mean(err**2))),
                direction_pct=pct, nonflat=moves)


def detailed_scores(actual, predictions, ref):
    """Extended comparison metrics including near-zero-guarded MAPE and sMAPE."""
    base = scores(actual, predictions, ref)
    y = np.asarray(actual, dtype=float)
    p = np.asarray(predictions, dtype=float)
    valid_mape = np.abs(y) >= 1.0
    denom_smape = np.abs(y) + np.abs(p)
    valid_smape = denom_smape >= 1.0
    base["mape_pct"] = float(100.0 * np.mean(np.abs(p[valid_mape] - y[valid_mape]) / np.abs(y[valid_mape]))) if valid_mape.any() else float(np.nan)
    base["smape_pct"] = float(200.0 * np.mean(np.abs(p[valid_smape] - y[valid_smape]) / denom_smape[valid_smape])) if valid_smape.any() else float(np.nan)
    return base


def run(download=False):
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(42)
    setup(download)
    prices, history = windows()
    verified = ROOT/"artifacts/verification"
    report = json.loads((verified/"november_2026.json").read_text())["restricted"]
    if hashlib.sha256((STUDY/"restricted.txt").read_bytes()).hexdigest() != report["model_sha256"]:
        raise ValueError("Replay model has changed")
    d = pd.read_csv(verified/"restricted.csv")
    index = pd.DatetimeIndex(pd.to_datetime(d[T], utc=True)).tz_convert(TZ)
    if not index.equals(SLOTS[336:]) or not d.scenario.eq("restricted").all():
        raise ValueError("Mismatched delivery hours")
    actual = prices.loc[index].to_numpy()
    np.testing.assert_allclose(d[Y], actual)
    ref = d.reference_rs_mwh.to_numpy()
    np.testing.assert_allclose(ref, price_references(prices, index).latest)
    print("Running Kronos-mini", flush=True)
    with torch.no_grad():
        k = kronos(history)
    print("Running TimesFM", flush=True)
    with torch.no_grad():
        tf = timesfm_prices([prices.loc[f.index].to_numpy() for f in history])
    outputs = {"LightGBM": d.forecast_rs_mwh.to_numpy(), "Kronos-mini": k, "TimesFM 2.5": tf}
    result = {name: scores(actual, p, ref) for name, p in outputs.items()}
    payload = json.dumps(result, indent=2, allow_nan=False)
    pd.DataFrame(outputs, index=index).to_csv(BASE/"predictions.csv", index_label=T)
    (BASE/"comparison.json").write_text(payload)
    print(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Install pinned official code and weights")
    run(parser.parse_args().download)
