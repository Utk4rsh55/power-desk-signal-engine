# Power Desk · Day-ahead electricity forecasts and market signals

Power Desk forecasts 24 hourly market clearing prices (MCP) for the Indian Energy Exchange day-ahead market (IEX DAM). It compares each forecast with a recent same-hour price, explains the main drivers and flags changes larger than the usual error for that hour. The dashboard uses LightGBM for new forecasts. Benchmarks include TimesFM, Kronos-mini and simple forecasts that repeat a previous price.

**The default LightGBM model reduced mean absolute error by 19.51% in November 2026.** Across 720 hours it missed by ₹652.92/MWh on average, compared with ₹811.16/MWh for the same-hour baseline. It won on 22 of 30 days, with the largest hourly error at 19:00 IST. Both the model and the reference used the same information cutoff.

| Frozen model, November 2026 | Baseline MAE | Model MAE | Reduction | Days won |
|---|---:|---:|---:|---:|
| Restricted to earlier hours (default) | 811.16 | 652.92 | 19.51% | 22/30 |
| Full prior-day price curve available | 699.11 | 536.74 | 23.22% | 17/30 |

Errors are in ₹/MWh. The second scenario depends on the complete prior-day DAM curve being published by 11:00 IST. This was a later-month replay of frozen models. Files can be revised, and historical publication timestamps were unavailable. See [November replay](#november-replay) for the sources and evaluation method.

## Forecast a delivery day

From the project root, start the local research dashboard with `python -m streamlit run app/main.py`. It opens on **Price Forecasting**. A code-only checkout without the private bundle opens the simulated example described below.

1. Choose **Fetch from IEX**, select the delivery date and click **Fetch and predict 24 hours**. This requests 14 days of quarter-hour DAM data and uses Open-Meteo if the local weather cache is incomplete. Alternatively, choose **Upload CSV or XLSX** to inspect your own file's dates before prediction. A one-day export will fail the history check.
2. Leave the publication checkbox clear unless all prior-day prices were known by 11:00 IST. Optional Google News RSS retrieval only uses timestamped headlines from the 48 hours before that cutoff. VADER sentiment is context only. Sparse historical coverage precludes treating those headlines as a validated price predictor.
3. Inspect **Market Signals** for the same forecast, select an hour, and review the three largest LightGBM contributions. Changing the source, file, date or assumptions clears the old result. The forecast download includes all hours, signed changes, watch status and attribution components.

**How the watchlist works.** Direction compares the prediction with the latest allowed same-hour price. The model predicts an adjustment to this reference. TreeSHAP explains that adjustment before the zero price floor. The base value plus the three displayed contributions and the remaining contributions reconstruct the adjustment.

For each model and hour, the error range uses the 80th percentile of absolute errors on 364 days from 2 September 2023 through 30 August 2024. The price range is floored at zero. An hour goes on watch only when the absolute predicted change exceeds that error threshold. A changed model, missing calibration or earlier forecast origin disables watch classification. These ranges are empirical and may change with market conditions. They do not give the probability of a specific movement.

On the separate November 2026 replay, the default range covered **79.58% of 720 hours**. The rule flagged 49 hours. The published-curve range covered 81.39% and flagged 106 hours. The calibration period was previously used for exploratory analysis, and performance on other seasons remains uncertain. Run `python -m src.calibration` after restoring the model, feature and November bundles to recreate the thresholds and audit coverage.

## Run the offline demo

From a clean checkout with Python 3.11–3.14, install the demo dependencies and open Streamlit.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-demo.txt
python -m pytest -q tests/test_portable.py
python -m streamlit run app/main.py
```

The code-only version trains a small LightGBM model on simulated data and uses 45 later simulated days to estimate hourly error ranges. It holds out the final day for the forecast, watchlist and driver explanations. It needs no credentials or market files. Run `python -m src.demo` for the same example as CSV. Synthetic values are confined to this example.

The six research tabs require the separate local bundle described under [Distribution](#distribution).

## Ask the Desk Agent

1. Generate a forecast with **Fetch from IEX** or **Upload CSV or XLSX**. The app saves the original 24 hourly results, reference values, generation time, model fingerprint and explanations locally. Each rerun gets its own ID.
2. Open **Desk Agent** and choose the run by delivery date and ID. Ask one question at a time, such as “Which hours should I watch?”, “Explain 7 pm” or “Did we beat the reference?” Times are in IST.
3. Click **Verify against IEX now**. Alternatively, enable the 15-minute check for the selected run. It checks immediately and retries while the dashboard session stays open and the run remains selected. Closing the session ends polling. A partial or unavailable report leaves the run pending.
4. The agent averages each set of four published DAM blocks, checks all 24 timestamps and compares the saved forecast and reference against the same prices. It keeps the first complete report. Download the hourly errors or open **Monthly performance** for aggregate results.

The local agent uses a TF-IDF text classifier and linear support vector machine to choose among six question types. Python tools compute answers directly from the selected forecast, its LightGBM explanations and verified results. The agent accepts focused questions in English. It has no external language model, brokerage connection or order execution. The code-only demo supports the same questions on simulated data.

**Privacy and evaluation.** The local dashboard is intended for a single trusted user. Anyone with dashboard access can see saved runs. Keep `artifacts/desk/forecasts.sqlite3` private. The database is excluded from the source package. Verification never sends your uploaded file or questions to IEX. Monthly results use the earliest saved run per delivery date within a source, scenario and model fingerprint. A later rerun cannot replace the first score. Results include retrospective runs, since a timestamp alone cannot establish what was known before publication. Compare like-for-like delivery dates and collect new forecasts before actual prices are available to assess future performance.

## Foundation model benchmark

The [comparison script](src/foundation.py) evaluates [Kronos-mini](https://github.com/shiyu-coder/Kronos), [TimesFM 2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch) and the frozen restricted LightGBM model on the same 720 hours in November 2026. Both pretrained models run zero-shot without retraining on IEX data, and are **not** given matching exogenous covariates:

- **LightGBM (`restricted.txt`)** is supervised-trained on 2018–2023 IEX history with 138 market, 5-city weather and calendar inputs.
- **TimesFM 2.5** runs strictly zero-shot **univariate** on a truncated **323-hour (~13.5-day)** MCP window (`forecast 37`, keeping `[13:37]`) with **zero** weather, calendar or bid covariates.
- **Kronos-mini** is an exploratory **financial-OHLCV candlestick architecture probe** rather than a peer IEX baseline—it converts four 15-minute MCP blocks into synthetic hourly OHLC bars, adds `MCV` and `MCV × MCP`, and averages projected OHLC4.

No substitute network is scored under either foundation model name. The original archived experiments used different models and are excluded from the active bundle.

The inputs stop at the previous day's 10:00 hour. The sequence models receive 323 hours, forecast 37 steps and discard the 13 steps before delivery. TimesFM receives hourly mean MCP. Kronos receives hourly open, high, low and close from the four quarter-hour prices, average cleared power and average price times cleared power. Its projected OHLC mean approximates the hourly price and is not an exact four-block average. The comparison uses the same cutoff and reference, with different inputs and model architectures. It is an exploratory replay, not evidence of prospective profitability.

To reproduce the comparison, install Git, restore the November inputs and run the verification script first. The optional dependency set is separate from the dashboard. The initial download stores approximately 958 MB of pinned weights plus Kronos source in `artifacts/foundation/`. Subsequent offline runs omit `--download`.

```powershell
python -m pip install -r requirements-foundation.txt
python -m src.validate_recent
python -m src.foundation --download
```

The dashboard reads the completed comparison from `artifacts/foundation/comparison.json`. New delivery-day forecasts use LightGBM only.

| November 2026 · 720 delivery hours | MAE (₹/MWh) | RMSE (₹/MWh) | Direction on 676 non-flat moves |
|---|---:|---:|---:|
| LightGBM | 652.92 | 1,182.77 | 72.78% |
| TimesFM 2.5 | 856.08 | 1,320.72 | 63.31% |
| Kronos-mini | 3,031.79 | 3,962.13 | 48.52% |

Only LightGBM beat the ₹811.16/MWh same-hour baseline on MAE in this replay. Kronos-mini produced 198 zero prices after applying the nonnegative floor. Treat its result as a test of this particular transfer from financial candles to hourly power prices. The run used three sampled paths with seed 42. It does not establish how a model trained on electricity data would perform.

## What would a simple rule predict?

The [EDA notebook](notebooks/01_market_eda.ipynb) shows a 0.90 correlation between prices one day apart. Repeating the previous day's entire price curve gave ₹675.87/MWh MAE, assuming the curve had been published by the forecast cutoff.

In the [follow-up experiment](src/experiments.py) I trained LightGBM to estimate the change from each reference. With the original information limit the error fell from ₹762.91 to ₹654.06/MWh. Assuming a published curve it fell from ₹675.87 to ₹588.24/MWh. These are retrospective comparisons on a year already examined during development. The independent November 2026 evaluation used the same two models without retraining.

Both adjustment models use absolute-error loss, 140 trees, up to 20 leaves per tree and a learning rate of 0.04. I compared feature groups using mean MAE over four chronological windows. The restricted model retained 138 price, calendar, market and weather inputs. The published model retained 103 inputs, adding the previous day's same-hour price and dropping the market bid and volume features. The [forecast function](src/forecast.py) adds each estimated change to its reference and floors the result at zero.

### November replay

The [evaluation script](src/validate_recent.py) reads IEX DAM snapshots for [18–31 October 2026](https://www.iexindia.com/market-data/day-ahead-market/market-snapshot?dp=SELECT_RANGE&fromDate=18-10-2026&toDate=31-10-2026&interval=ONE_FOURTH_HOUR&showGraph=false) and [1–30 November 2026](https://www.iexindia.com/market-data/day-ahead-market/market-snapshot?dp=SELECT_RANGE&fromDate=01-11-2026&toDate=30-11-2026&interval=ONE_FOURTH_HOUR&showGraph=false), plus [Open-Meteo](https://open-meteo.com/en/docs) weather. It checks 4,224 quarter-hour blocks, uses October for initial history and passes only the allowed inputs to the forecast function for each November day. It attaches actual prices after prediction. The default model's MAE was ₹1,324.39/MWh from 18:00 through 21:00 IST and ₹518.63/MWh at other hours.

With the saved study models, run `python -m src.validate_recent` to replay cached inputs or add `--download` to fetch missing inputs. The script writes predictions, scores and model hashes to `artifacts/verification/`. Keep the original files for exact reproduction. Later downloads can differ.

## Try a forecast

With the local data bundle, run `python -m src.benchmarks` to audit the historical LightGBM replay. Run `python -m src.experiments` to rebuild the two adjustment models in `artifacts/study/` if needed. Start Streamlit using the instructions below. In **Price Forecasting**, choose **Run demo forecast** to estimate 1 September 2024 from the preceding 14 days, without any prices from the target date.

For file-based prediction, select **Upload CSV or XLSX** and choose the delivery date. The basic forecast is also available from PowerShell.

```powershell
python -m src.forecast history.csv 2024-09-01
python -m src.forecast history.csv 2024-09-01 --case published --online
```

- Supply consecutive 15-minute or hourly IST blocks starting at midnight 14 days before delivery. Each hour averages four quarter-hours. Use ISO timestamps like `2024-08-18 00:00`. Naive timestamps mean IST. Use positive hourly bids and nonnegative prices and volume. The two supported workbook styles are a TimeStamp column with IEX headers and a Date / Time Block snapshot.
- For the default restricted case, provide `timestamp_ist,mcp_rs_mwh,purchase_bid_mw,sell_bid_mw,mcv_mw` through the previous day's 10:00 hour inclusive. For the published case provide at least `timestamp_ist,mcp_rs_mwh` through 23:00. Only use this case if you know the entire price curve was available before the cutoff. Both scenarios reject forecasts before the modeled 11:00 IST origin.
- Both use lagged weather through 10:00. Use the local weather cache, allow Open-Meteo with the checkbox or `--online`, or include hourly columns named `{city}_{variable}` for the five cities and five variables in `src/ingest.py`. Online lookup sends city coordinates, variables and dates. It does not upload market prices. Recent weather may come from model estimates and revised observations may differ from those available originally.
- Outputs contain 24 forecasts and the reference price, change, scenario, delivery hour and assumed forecast origin. Later runs simulate the cutoff. Keep the real generation time and source receipt times separately for prospective scoring. On the dashboard use **Download forecast and signals**. No scheduled jobs or trades run.

## Problem and objectives

A desk preparing for tomorrow needs the entire price curve before tomorrow's demand, weather and bids are observed. Evening spikes can dominate errors even when typical hours look accurate. The objectives are to respect that information boundary, beat useful naive forecasts, measure errors across market conditions and make the predictions inspectable. All times are IST (Asia/Kolkata).

## Data and coverage

| Input | Role and coverage in the saved bundle |
|---|---|
| Local electricity price workbook | Historical DAM price matrices for 2015–2017. Some early hours lack market volumes. |
| Indian Energy Exchange – Time Series Forecasting (Kaggle), DAM.xlsx | 58,440 hourly records after aggregation, 1 Jan 2018 through 31 Aug 2024. Prices, purchase and sell bids, cleared and scheduled power. |
| DAM Market Snapshot workbook | Isolated 15 Dec 2026 snapshot at root; skipped during archive training ingestion (usable via manual upload/replay). |
| Indian Energy Exchange Data (Mendeley Data), Stata file | 2,742 daily DAM and GDAM records from 1 Apr 2022 through 31 Dec 2025. Context only. |
| Open-Meteo | Hourly temperature, humidity, solar, wind and other weather for Delhi, Mumbai, Ahmedabad, Chennai and Kolkata. |
| Calendar and optional Google News RSS | Indian holidays and calendar cycles. Ingestion supports VADER daily sentiment. Feed history can be sparse and changes with retrieval time. |

The hourly file has 84,768 rows with gaps. Quarter-hour blocks aggregate to hours. The app distinguishes measured hourly series from daily context and reports missing hours. MW denotes power, MWh energy and ₹/MWh price. The model-ready period begins on 9 Jan 2018 after filtering for available features.

### Distribution

This is a code repository with a separate local data and model bundle. No redistribution license was found alongside the local exchange workbooks or Stata file. Public redistribution permission remains unverified. Keep the files private and obtain permission from the respective providers before sharing any raw data, derived records or fitted artifacts. Check weather and news terms independently. The ignore rules exclude local data, spreadsheets, artifacts, backups, secrets and caches. They cannot protect files already tracked.

## Local research setup

From the project root in PowerShell, activate your virtual environment and run:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app/main.py
```

The standard dashboard reads the following local resources.

| Folder | Files and purpose |
|---|---|
| `data/processed/` | `market_hourly.parquet`, `market_features.parquet` and `market_daily_context.parquet` supply history, replay inputs and daily context. |
| `data/raw/` | `weather_open_meteo_cache.parquet` supplies cached weather for market-only uploads. |
| `artifacts/study/` | `restricted.txt` and `published.txt` are the two LightGBM models. Keep `error_bands.json`, `ablation.csv` and `results.json` with them. |
| `data/verification/` | Saved October and November reports and weather support the independent replay. |
| `artifacts/verification/` | November hourly predictions, actuals and the score report with model hashes. |
| `artifacts/foundation/` | `predictions.csv` and `comparison.json` enable the three-model replay with `artifacts/verification/restricted.csv`. Only recomputing the benchmark requires the downloaded model code and weights. |

### Explore the six tabs

- **Price Forecasting** opens by default. Generate a new forecast, or expand historical replay to compare a saved delivery day with actual prices.
- **Market Signals** shows the current forecast and watchlist (`direction` `Rise`/`Fall`/`No-signal`, `expected_magnitude`, `confidence_tier`, `key_drivers`, `status`, and `watchlist_flag`; never emits `Rise`/`Fall` when `status` is `No clear signal`). Note that the default symmetric `p80(|error|)` calibration can suppress right-skewed evening spikes, so `watchlist()` also supports configurable asymmetric thresholds (`lower_radius`/`upper_radius`). A separate replay lets you inspect earlier price movements.
- **Model Comparison** reports MAE, RMSE, MAPE, sMAPE, direction, and sliced breakdowns by hour bucket, weekday/weekend, Indian season, and volatility regime. MAPE excludes prices below ₹1/MWh and sMAPE excludes near-zero denominators (`|y|+|p| < 1`). Direction excludes actual moves of zero relative to the same-hour reference.
- **Explainable AI** reconstructs each historical LightGBM prediction from the same-hour reference, base adjustment, feature impacts and zero floor. The global ranking averages absolute impacts over the full year.
- **Market Overview** shows market prices, volumes, gaps and seasonal patterns.
- **Desk Agent** answers focused questions, checks saved forecasts against IEX and summarizes daily and monthly errors.

The annual replay covers September 2023 through August 2024. Select November 2026 in Price Forecasting or Market Signals to switch among all three models for the 720 hours with matched data. The app checks timestamps, reference prices and saved scores before displaying the comparison.

### Reproduction and tests

Use a separate working copy when rebuilding outputs. The following steps overwrite local research files. Preserve the inputs used in any reported results. For a rebuild from authorized raw files, run `python -m src.ingest` and `python -m src.build_features` first, then `python -m src.train_models --run` (which delegates to `src.experiments`). Ingestion discovers local source files and calls external services. Revisions can change the results.

```powershell
python -m src.experiments
python -m src.validate_recent --download
python -m src.calibration
python -m src.benchmarks
python -m pytest -q -p no:cacheprovider
```

The feature study uses four expanding training windows, each followed by a 122-day gap and a 180-day evaluation period. Each model uses only features that vary in its training window. The two scenarios select feature groups by mean validation MAE, then refit through 31 August 2023. The subsequent annual replay begins on 2 September 2023. These are retrospective results. Market revisions, price spikes and changing weather can limit future accuracy.

Full regression tests require the research data. A code-only checkout supports `python -m pytest -q tests/test_portable.py`. The dashboard and standard tests do not load the pretrained model weights. See the [foundation benchmark](#foundation-model-benchmark) to regenerate the optional comparison.
