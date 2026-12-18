"""Forecast watchlist, unified signal schema, and historical comparisons. No trade execution.

Limitation of symmetric p80(|error|) error bands:
    The stored calibration in artifacts/study/error_bands.json uses the hourly 80th
    percentile of historical |y - pred| (e.g., ₹2,581.82/MWh at 19:00 IST). Because
    electricity price spikes are strongly right-skewed, a symmetric ±radius gate can
    suppress actionable ₹1,000–2,500/MWh evening moves as "No clear signal" while
    overstating downside error bands. `watchlist()` and `MarketSignalEngine.indicators()`
    therefore support configurable `lower_radius` / `upper_radius` and `min_edge_rs`
    thresholds while preserving the saved symmetric calibration as the default baseline.
"""
import json

import numpy as np
import pandas as pd

from src.benchmarks import T, TZ
from src.calibration import BANDS, fingerprint


def format_key_drivers(frame, shap_frame=None):
    """Build a concise per-row summary of top 3 SHAP/feature drivers when available."""
    if {"driver_1", "impact_1"}.issubset(frame.columns):
        rows = []
        for row in frame.itertuples(index=False):
            parts = []
            for rank in (1, 2, 3):
                name = getattr(row, f"driver_{rank}", None)
                val = getattr(row, f"impact_{rank}", None)
                if pd.notna(name) and pd.notna(val):
                    parts.append(f"{str(name).replace('_', ' ')} ({float(val):+,.0f})")
            rows.append(", ".join(parts) if parts else "Not available")
        return rows
    if shap_frame is not None:
        meta_cols = {"base", "floor"}
        feat_cols = [c for c in shap_frame.columns if c not in meta_cols]
        if feat_cols:
            aligned = shap_frame.reindex(pd.DatetimeIndex(frame[T]))[feat_cols]
            if not aligned.isna().all(axis=None):
                vals = aligned.to_numpy(dtype=float)
                cols = np.asarray(feat_cols)
                rows = []
                for r in vals:
                    if not np.isfinite(r).any():
                        rows.append("Not available")
                        continue
                    top_idx = np.argsort(-np.abs(np.nan_to_num(r, nan=0.0)))[:3]
                    rows.append(", ".join(
                        f"{cols[i].replace('_', ' ')} ({r[i]:+,.0f})" for i in top_idx
                    ))
                return rows
    return ["Not available"] * len(frame)


def build_signal_fields(
    forecast,
    reference,
    *,
    lower_radius=None,
    upper_radius=None,
    min_edge_rs=0.0,
    calibrated=True,
    key_drivers=None,
):
    """Compute unified signal fields: direction, expected_magnitude, confidence_tier, status, watchlist_flag."""
    f = np.asarray(forecast, dtype=float)
    r = np.asarray(reference, dtype=float)
    delta = f - r
    magnitude = np.abs(delta)

    if not calibrated or lower_radius is None or upper_radius is None:
        status = np.full(len(delta), "Uncalibrated", dtype=object)
        active = magnitude > float(min_edge_rs)
        direction = np.where(~active, "No-signal", np.where(delta > 0, "Rise", "Fall"))
        confidence = np.full(len(delta), "Low", dtype=object)
        watch_flag = np.zeros(len(delta), dtype=bool)
        lo_band = np.full(len(delta), np.nan, dtype=float)
        hi_band = np.full(len(delta), np.nan, dtype=float)
    else:
        lo_rad = np.asarray(lower_radius, dtype=float)
        hi_rad = np.asarray(upper_radius, dtype=float)
        if not np.isfinite(lo_rad).all() or not np.isfinite(hi_rad).all() or (lo_rad < 0).any() or (hi_rad < 0).any():
            raise ValueError("Invalid calibration. Rebuild the hourly error bands.")
        eff_lo = np.maximum(lo_rad, float(min_edge_rs))
        eff_hi = np.maximum(hi_rad, float(min_edge_rs))
        is_watch = (delta > eff_hi) | (delta < -eff_lo)
        status = np.where(is_watch, "Watch", "No clear signal")
        # Never emit Rise or Fall when status is "No clear signal"
        direction = np.where(~is_watch, "No-signal", np.where(delta > 0, "Rise", "Fall"))
        excess_ratio = np.where(
            delta >= 0,
            delta / np.maximum(eff_hi, 1e-6),
            (-delta) / np.maximum(eff_lo, 1e-6),
        )
        confidence = np.where(
            ~is_watch,
            "Low",
            np.where(excess_ratio >= 1.5, "High", "Medium"),
        )
        watch_flag = is_watch.astype(bool)
        lo_band = np.maximum(0.0, f - lo_rad)
        hi_band = f + hi_rad

    drivers = list(key_drivers) if key_drivers is not None else ["Not available"] * len(delta)
    return {
        "direction": direction,
        "expected_magnitude": magnitude,
        "confidence_tier": confidence,
        "key_drivers": drivers,
        "status": status,
        "watchlist_flag": watch_flag,
        "lower_rs_mwh": lo_band,
        "upper_rs_mwh": hi_band,
    }


def watchlist(
    result,
    *,
    synthetic_radius=None,
    lower_radius=None,
    upper_radius=None,
    min_edge_rs=0.0,
):
    """Interpret a new delivery day without consulting its actual prices."""
    day = result.copy()
    hours = pd.DatetimeIndex(day[T]).tz_convert(TZ)
    if len(day) != 24 or not hours.equals(pd.date_range(hours[0].normalize(), periods=24, freq="h")):
        raise ValueError("Need one complete delivery day")
    case = day.scenario.iloc[0]
    if day.scenario.nunique() != 1 or not np.isfinite(day[["forecast_rs_mwh", "reference_rs_mwh"]]).all().all():
        raise ValueError("Expected one scenario with finite prices")

    delta = day.forecast_rs_mwh - day.reference_rs_mwh
    day["change_pct"] = 100 * delta / day.reference_rs_mwh.replace(0, np.nan)
    drivers = format_key_drivers(day)

    lo_rad = hi_rad = None
    calibrated = False
    if lower_radius is not None and upper_radius is not None:
        lo_rad = np.asarray(lower_radius, dtype=float)[hours.hour]
        hi_rad = np.asarray(upper_radius, dtype=float)[hours.hour]
        calibrated = True
    elif case == "synthetic" and synthetic_radius is not None:
        rad = np.asarray(synthetic_radius, dtype=float)[hours.hour]
        lo_rad, hi_rad = rad, rad
        calibrated = True
    elif case in ("restricted", "published") and BANDS.is_file():
        info = json.loads(BANDS.read_text())[case]
        if (day.forecast_origin_ist.min() >= pd.Timestamp(info["available_from"])
                and fingerprint(case) == info["model_sha256"]):
            rad = np.asarray(info["radius"], dtype=float)[hours.hour]
            lo_rad, hi_rad = rad, rad
            calibrated = True

    signals = build_signal_fields(
        day.forecast_rs_mwh,
        day.reference_rs_mwh,
        lower_radius=lo_rad,
        upper_radius=hi_rad,
        min_edge_rs=min_edge_rs,
        calibrated=calibrated,
        key_drivers=drivers,
    )
    for col, values in signals.items():
        if calibrated or col not in ("lower_rs_mwh", "upper_rs_mwh"):
            day[col] = values
    return day


class MarketSignalEngine:
    @staticmethod
    def indicators(
        day,
        model,
        *,
        min_edge_rs=25.0,
        radius=None,
        lower_radius=None,
        upper_radius=None,
        shap_frame=None,
    ):
        if model not in ("lightgbm", "Kronos-mini", "TimesFM 2.5"):
            raise ValueError("Unknown forecast model")
        hours = pd.DatetimeIndex(day.timestamp_ist).tz_convert("Asia/Kolkata")
        if len(hours) != 24 or not hours.equals(pd.date_range(hours[0].normalize(), periods=24, freq="h")):
            raise ValueError("Select one complete IST delivery day")
        forecast, ref = day[model].to_numpy(float), day.latest.to_numpy(float)
        if not np.isfinite([forecast, ref]).all():
            raise ValueError("Missing forecast or reference")
        delta = forecast - ref

        lo_rad = hi_rad = None
        calibrated = False
        if lower_radius is not None and upper_radius is not None:
            lo_rad = np.asarray(lower_radius, dtype=float)[hours.hour]
            hi_rad = np.asarray(upper_radius, dtype=float)[hours.hour]
            calibrated = True
        elif radius is not None:
            rad = np.asarray(radius, dtype=float)[hours.hour]
            lo_rad, hi_rad = rad, rad
            calibrated = True

        drivers = format_key_drivers(day, shap_frame=shap_frame)
        signals = build_signal_fields(
            forecast,
            ref,
            lower_radius=lo_rad,
            upper_radius=hi_rad,
            min_edge_rs=min_edge_rs,
            calibrated=calibrated,
            key_drivers=drivers,
        )
        pct = np.divide(100 * delta, ref, out=np.full(24, np.nan), where=ref != 0)
        return pd.DataFrame({
            "Hour IST": hours.strftime("%H:%M"),
            "Forecast": forecast,
            "Latest same hour": ref,
            "Direction": signals["direction"],
            "Change": delta,
            "Magnitude": signals["expected_magnitude"],
            "Change %": pct,
            "Confidence": signals["confidence_tier"],
            "Status": signals["status"],
            "direction": signals["direction"],
            "expected_magnitude": signals["expected_magnitude"],
            "confidence_tier": signals["confidence_tier"],
            "key_drivers": signals["key_drivers"],
            "status": signals["status"],
            "watchlist_flag": signals["watchlist_flag"],
        })
