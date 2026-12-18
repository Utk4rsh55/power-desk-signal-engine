"""Data ingestion pipeline for the Power Desk Signal Engine.

Recursively scans the workspace for IEX market files (.csv, .xlsx/.xls, .dta, .zip),
prints a per-file/sheet summary, normalizes timestamps to Asia/Kolkata (IST),
deduplicates overlapping records into a clean hourly market table, enriches with
Open-Meteo hourly weather (5 major Indian demand hubs), Google News RSS
power-market headlines + VADER sentiment, and Indian calendar/seasonality features,
and saves the final unified table to data/processed/market_hourly.parquet.
"""

from __future__ import annotations

import calendar
import io
import logging
import re
import time
import zipfile
from pathlib import Path
from typing import Iterable

import feedparser
import holidays
import numpy as np
import pandas as pd
import requests
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ingest")

IST_TZ = "Asia/Kolkata"

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = WORKSPACE_ROOT / "data" / "processed"
RAW_DIR = WORKSPACE_ROOT / "data" / "raw"
OUTPUT_PARQUET = PROCESSED_DIR / "market_hourly.parquet"
DAILY_CONTEXT_PARQUET = PROCESSED_DIR / "market_daily_context.parquet"
WEATHER_CACHE_PARQUET = RAW_DIR / "weather_open_meteo_cache.parquet"
NEWS_CACHE_PARQUET = PROCESSED_DIR / "news_headlines_daily.parquet"

SKIP_DIRS = {
    "backups",
    "work",
    "docs",
    "processed",
    "artifacts",
    "app",
    "tests",
    "src",
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
}

SUPPORTED_EXTS = {".csv", ".xlsx", ".xls", ".dta"}

CITIES: dict[str, tuple[float, float]] = {
    "delhi": (28.6139, 77.2090),
    "mumbai": (19.0760, 72.8777),
    "ahmedabad": (23.0225, 72.5714),
    "chennai": (13.0827, 80.2707),
    "kolkata": (22.5726, 88.3639),
}

WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "shortwave_radiation",
    "precipitation",
]

NEWS_QUERIES = [
    "India power demand OR electricity prices OR IEX",
    "Indian Energy Exchange OR coal shortage power OR peak power India",
    "India grid power generation OR thermal power OR renewable energy tariff",
]

TIME_BLOCK_RE = re.compile(r"^\s*(\d{1,2}:\d{2})\s*-\s*(\d{1,2}:\d{2})\s*$")
MONTH_TITLE_RE = re.compile(
    r"Weighted average price in\s+([A-Za-z]+)\s*,\s*(\d{4})\s+at\s+IEX",
    re.IGNORECASE,
)


def _should_skip_path(path: Path) -> bool:
    if path.name in {"Power-Desk-Source.zip", "DAM_Market Snapshot.xlsx"} or (
        path.parent == WORKSPACE_ROOT / "data"
        and path.name in {"demo_upload_2024-09-01.csv", "IEX_05-18_Dec_2026.csv"}
    ):
        return True
    parts = set(path.relative_to(WORKSPACE_ROOT).parts)
    if parts & SKIP_DIRS:
        return True
    # Also skip data/processed specifically while keeping data/raw
    try:
        path.relative_to(PROCESSED_DIR)
        return True
    except ValueError:
        pass
    # Skip temporary Excel lock files
    if path.name.startswith("~$"):
        return True
    return False


def discover_raw_files(root: Path = WORKSPACE_ROOT) -> list[Path]:
    """Recursively discover .csv, .xlsx, .xls, .dta, and .zip files in the workspace."""
    found: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if _should_skip_path(p):
            continue
        if p.suffix.lower() in SUPPORTED_EXTS | {".zip"}:
            found.append(p)
    return found


def _to_ist_series(ts: pd.Series) -> pd.Series:
    """Convert a datetime-like series to timezone-aware Asia/Kolkata timestamps."""
    parsed = pd.to_datetime(ts, errors="coerce")
    if getattr(parsed.dt, "tz", None) is None:
        return parsed.dt.tz_localize(
            IST_TZ, ambiguous="NaT", nonexistent="shift_forward"
        )
    return parsed.dt.tz_convert(IST_TZ)


def _format_date_range(ts: pd.Series | None) -> str:
    if ts is None or ts.empty:
        return "N/A"
    valid = ts.dropna()
    if valid.empty:
        return "N/A"
    return f"{valid.min()} -> {valid.max()}"


def _print_summary_entry(
    source_label: str,
    columns: Iterable[str],
    row_count: int,
    date_range: str,
    parsed_note: str,
) -> None:
    cols_list = [str(c) for c in columns]
    cols_preview = ", ".join(cols_list[:8])
    if len(cols_list) > 8:
        cols_preview += f", ... (+{len(cols_list) - 8} more)"
    print(
        f"  - {source_label}\n"
        f"      Rows: {row_count:,} | Date range: {date_range} | Status: {parsed_note}\n"
        f"      Columns ({len(cols_list)}): [{cols_preview}]"
    )


def _parse_snapshot_sheet(df_raw: pd.DataFrame, source_label: str) -> pd.DataFrame | None:
    """Parse IEX Market Snapshot Excel layout (header row with Date, Hour, Time Block...)."""
    header_idx: int | None = None
    for idx in range(min(20, len(df_raw))):
        row_vals = [str(v).strip().lower() for v in df_raw.iloc[idx].tolist()]
        if "date" in row_vals and ("time block" in row_vals or "hour" in row_vals):
            header_idx = idx
            break
    if header_idx is None:
        return None

    headers = [str(v).strip() for v in df_raw.iloc[header_idx].tolist()]
    df = df_raw.iloc[header_idx + 1 :].copy()
    df.columns = headers

    if "Time Block" not in df.columns or "Date" not in df.columns:
        return None

    tb_str = df["Time Block"].astype(str).str.strip()
    tb_match = tb_str.str.extract(TIME_BLOCK_RE)
    valid_mask = tb_match[0].notna()
    df = df.loc[valid_mask].copy()
    if df.empty:
        return None

    start_hhmm = tb_match.loc[valid_mask, 0].str.zfill(5)
    date_parsed = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    ts_str = date_parsed.dt.strftime("%Y-%m-%d") + " " + start_hhmm + ":00"
    df["timestamp_ist"] = _to_ist_series(ts_str).dt.floor("h")

    out = _extract_standard_market_columns(
        df,
        source_label=source_label,
        source_priority=3,
        granularity="15min_to_hourly",
    )
    return out


def _parse_monthly_matrix_sheet(
    df_raw: pd.DataFrame, source_label: str
) -> pd.DataFrame | None:
    """Parse stacked monthly 96-slot x 31-day IEX MCP sheets (Rs/kWh -> Rs/MWh)."""
    if df_raw.shape[1] < 5:
        return None

    # Find all month title rows in column 1 (or any early column)
    month_blocks: list[tuple[int, int, int, bool]] = []
    for idx in range(len(df_raw)):
        for col_idx in range(min(3, df_raw.shape[1])):
            val = str(df_raw.iloc[idx, col_idx])
            m = MONTH_TITLE_RE.search(val)
            if m:
                mon_str, yr_str = m.group(1), m.group(2)
                try:
                    mon_num = pd.to_datetime(mon_str, format="%b").month
                except ValueError:
                    try:
                        mon_num = pd.to_datetime(mon_str, format="%B").month
                    except ValueError:
                        continue
                is_kwh = False
                if idx + 1 < len(df_raw):
                    unit_row_txt = " ".join(
                        str(x).lower() for x in df_raw.iloc[idx + 1, :4].tolist()
                    )
                    if "rs/ kwh" in unit_row_txt or "rs/kwh" in unit_row_txt:
                        is_kwh = True
                month_blocks.append((idx, int(yr_str), mon_num, is_kwh))
                break

    if not month_blocks:
        return None

    frames: list[pd.DataFrame] = []
    for b_i, (start_idx, year, month, is_kwh) in enumerate(month_blocks):
        end_idx = (
            month_blocks[b_i + 1][0] if b_i + 1 < len(month_blocks) else len(df_raw)
        )
        # Locate the header row ('hour', 'slot', ...)
        hdr_idx = None
        for r in range(start_idx + 1, min(start_idx + 6, end_idx)):
            row_lower = [str(v).strip().lower() for v in df_raw.iloc[r, :4].tolist()]
            if "slot" in row_lower:
                hdr_idx = r
                break
        if hdr_idx is None:
            continue

        slot_col_idx = [
            i
            for i, v in enumerate(df_raw.iloc[hdr_idx, :4].tolist())
            if str(v).strip().lower() == "slot"
        ][0]
        day_start_col = slot_col_idx + 1
        days_in_month = calendar.monthrange(year, month)[1]
        max_day_cols = min(days_in_month, df_raw.shape[1] - day_start_col)
        if max_day_cols <= 0:
            continue

        sub = df_raw.iloc[hdr_idx + 1 : end_idx].copy()
        slot_match = sub.iloc[:, slot_col_idx].astype(str).str.strip().str.extract(
            TIME_BLOCK_RE
        )
        valid_slots = slot_match[0].notna()
        if not valid_slots.any():
            continue

        sub = sub.loc[valid_slots].copy()
        start_times = slot_match.loc[valid_slots, 0].str.zfill(5)

        day_cols = list(range(day_start_col, day_start_col + max_day_cols))
        values_df = sub.iloc[:, day_cols].copy()
        values_df.columns = [f"{year:04d}-{month:02d}-{d:02d}" for d in range(1, max_day_cols + 1)]
        values_df["start_time"] = start_times.values

        melted = values_df.melt(
            id_vars=["start_time"], var_name="date_str", value_name="mcp_raw"
        )
        melted["mcp_raw"] = pd.to_numeric(melted["mcp_raw"], errors="coerce")
        melted = melted.dropna(subset=["mcp_raw"])
        if melted.empty:
            continue

        multiplier = 1000.0 if is_kwh else 1.0
        melted["mcp_rs_mwh"] = melted["mcp_raw"] * multiplier
        ts_str = melted["date_str"] + " " + melted["start_time"] + ":00"
        melted["timestamp_ist"] = _to_ist_series(ts_str).dt.floor("h")
        frames.append(melted[["timestamp_ist", "mcp_rs_mwh"]])

    if not frames:
        return None

    combined = pd.concat(frames, ignore_index=True)
    hourly = (
        combined.groupby("timestamp_ist", as_index=False)["mcp_rs_mwh"]
        .mean()
    )
    hourly["purchase_bid_mw"] = np.nan
    hourly["sell_bid_mw"] = np.nan
    hourly["mcv_mw"] = np.nan
    hourly["final_scheduled_vol_mw"] = np.nan
    hourly["weighted_mcp_rs_mwh"] = np.nan
    hourly["source_file"] = source_label
    hourly["source_priority"] = 2
    hourly["granularity"] = "15min_to_hourly"
    return hourly


def _match_col(columns: Iterable[str], candidates: list[str]) -> str | None:
    norm_map = {
        re.sub(r"[^a-z0-9]+", " ", str(c).lower()).strip(): str(c) for c in columns
    }
    for cand in candidates:
        cand_norm = re.sub(r"[^a-z0-9]+", " ", cand.lower()).strip()
        if cand_norm in norm_map:
            return norm_map[cand_norm]
    for cand in candidates:
        cand_norm = re.sub(r"[^a-z0-9]+", " ", cand.lower()).strip()
        for k, orig in norm_map.items():
            if cand_norm in k:
                return orig
    return None


def _extract_standard_market_columns(
    df: pd.DataFrame,
    source_label: str,
    source_priority: int,
    granularity: str,
) -> pd.DataFrame:
    """Extract canonical IEX market columns from a DataFrame with timestamp_ist."""
    cols = list(df.columns)
    pb_col = _match_col(cols, ["Purchase Bid (MW)", "Purchase Bid", "purchasebid"])
    sb_col = _match_col(cols, ["Sell Bid (MW)", "Sell Bid", "totalsellbid", "sellbid"])
    mcv_col = _match_col(cols, ["MCV (MW)", "MCV", "totalmcv"])
    fsv_col = _match_col(
        cols, ["Final Scheduled Volume (MW)", "Final Scheduled Volume", "totalfsv"]
    )
    wmcp_col = _match_col(
        cols, ["Weighted MCP (Rs/MWh)", "Weighted MCP", "weightedmcprsmwh"]
    )
    mcp_col = _match_col(cols, ["MCP (Rs/MWh) *", "MCP (Rs/MWh)", "MCP", "mcprsmwh"])

    work = pd.DataFrame({"timestamp_ist": df["timestamp_ist"]})
    work["purchase_bid_mw"] = (
        pd.to_numeric(df[pb_col], errors="coerce") if pb_col else np.nan
    )
    work["sell_bid_mw"] = (
        pd.to_numeric(df[sb_col], errors="coerce") if sb_col else np.nan
    )
    work["mcv_mw"] = pd.to_numeric(df[mcv_col], errors="coerce") if mcv_col else np.nan
    work["final_scheduled_vol_mw"] = (
        pd.to_numeric(df[fsv_col], errors="coerce") if fsv_col else np.nan
    )
    work["mcp_rs_mwh"] = (
        pd.to_numeric(df[mcp_col], errors="coerce") if mcp_col else np.nan
    )
    work["weighted_mcp_rs_mwh"] = (
        pd.to_numeric(df[wmcp_col], errors="coerce") if wmcp_col else np.nan
    )

    if mcp_col and "kwh" in mcp_col.lower():
        work["mcp_rs_mwh"] *= 1000.0
    if wmcp_col and "kwh" in wmcp_col.lower():
        work["weighted_mcp_rs_mwh"] *= 1000.0

    work = work.dropna(subset=["timestamp_ist"])
    work = work.dropna(
        subset=["purchase_bid_mw", "sell_bid_mw", "mcv_mw", "mcp_rs_mwh"],
        how="all",
    )

    agg_cols = [
        "purchase_bid_mw",
        "sell_bid_mw",
        "mcv_mw",
        "final_scheduled_vol_mw",
        "mcp_rs_mwh",
        "weighted_mcp_rs_mwh",
    ]
    hourly = work.groupby("timestamp_ist", as_index=False)[agg_cols].mean()
    hourly["source_file"] = source_label
    hourly["source_priority"] = source_priority
    hourly["granularity"] = granularity
    return hourly


def _parse_standard_table(df: pd.DataFrame, source_label: str) -> pd.DataFrame | None:
    """Parse standard 15-min/hourly tabular IEX files (e.g., DAM.xlsx or CSVs)."""
    ts_col = _match_col(
        df.columns, ["TimeStamp", "timestamp", "datetime", "date_time", "Date"]
    )
    if ts_col is None:
        return None

    mcp_col = _match_col(
        df.columns, ["MCP (Rs/MWh) *", "MCP (Rs/MWh)", "MCP", "mcprsmwh"]
    )
    pb_col = _match_col(df.columns, ["Purchase Bid (MW)", "Purchase Bid"])
    if mcp_col is None and pb_col is None:
        return None

    work = df.copy()
    tb_col = _match_col(df.columns, ["Time Block", "slot"])
    if tb_col is not None and ts_col.lower() == "date":
        tb_match = work[tb_col].astype(str).str.strip().str.extract(TIME_BLOCK_RE)
        valid = tb_match[0].notna()
        work = work.loc[valid].copy()
        d_parsed = pd.to_datetime(work[ts_col], dayfirst=True, errors="coerce")
        ts_str = (
            d_parsed.dt.strftime("%Y-%m-%d")
            + " "
            + tb_match.loc[valid, 0].str.zfill(5)
            + ":00"
        )
        work["timestamp_ist"] = _to_ist_series(ts_str).dt.floor("h")
        granularity = "15min_to_hourly"
    else:
        parsed_ts = _to_ist_series(work[ts_col])
        diffs = parsed_ts.dropna().sort_values().diff().dropna()
        is_subhourly = (
            not diffs.empty and diffs.median() < pd.Timedelta(minutes=45)
        )
        work["timestamp_ist"] = parsed_ts.dt.floor("h")
        granularity = "15min_to_hourly" if is_subhourly else "hourly"

    return _extract_standard_market_columns(
        work,
        source_label=source_label,
        source_priority=3,
        granularity=granularity,
    )


def _parse_stata_daily_context(df: pd.DataFrame, source_label: str) -> pd.DataFrame | None:
    """Parse daily Stata IEX datasets (GDAM + DAM) in native daily units without /24 mixing."""
    cols_lower = {c.lower(): c for c in df.columns}
    if "date" not in cols_lower or "mcprsmwh" not in cols_lower:
        return None

    work = df.copy()
    date_col = cols_lower["date"]
    dates = pd.to_datetime(work[date_col], dayfirst=True, errors="coerce")
    work = work.loc[dates.notna()].copy()
    work["date"] = dates.loc[dates.notna()].dt.strftime("%Y-%m-%d")
    work["iex_segment"] = (
        work[cols_lower["iex"]].astype(str).str.upper().str.strip()
        if "iex" in cols_lower
        else "DAM"
    )
    numeric_cols = [
        "purchasebidmwh",
        "totalsellbidmwh",
        "solarbidmwh",
        "nonsolarsellbidmwh",
        "hydrosellbidmwh",
        "totalmcvmwh",
        "totalfsvmwh",
        "mcprsmwh",
        "weightedmcprsmwh",
    ]
    out = pd.DataFrame({"date": work["date"], "iex_segment": work["iex_segment"]})
    for c in numeric_cols:
        if c in work.columns:
            out[c] = pd.to_numeric(work[c], errors="coerce")
    out["source_file"] = source_label
    return out.sort_values(["date", "iex_segment"]).reset_index(drop=True)


def _inspect_and_parse_excel(
    source_obj: Path | io.BytesIO, label_prefix: str
) -> list[pd.DataFrame]:
    parsed_frames: list[pd.DataFrame] = []
    xl = pd.ExcelFile(source_obj)
    for sheet in xl.sheet_names:
        df_sheet = pd.read_excel(xl, sheet_name=sheet)
        label = f"{label_prefix} [{sheet}]"

        # Try 1: Standard tabular IEX format (DAM.xlsx, etc.)
        parsed = _parse_standard_table(df_sheet, label)
        if parsed is not None and not parsed.empty:
            _print_summary_entry(
                label,
                df_sheet.columns,
                len(df_sheet),
                _format_date_range(parsed["timestamp_ist"]),
                f"Parsed standard IEX table -> {len(parsed):,} hourly rows",
            )
            parsed_frames.append(parsed)
            continue

        # Try 2: Market Snapshot format
        parsed = _parse_snapshot_sheet(df_sheet, label)
        if parsed is not None and not parsed.empty:
            _print_summary_entry(
                label,
                df_sheet.iloc[3].tolist() if len(df_sheet) > 3 else df_sheet.columns,
                len(df_sheet),
                _format_date_range(parsed["timestamp_ist"]),
                f"Parsed Market Snapshot -> {len(parsed):,} hourly rows",
            )
            parsed_frames.append(parsed)
            continue

        # Try 3: Stacked monthly Rs/kWh matrix (DAM 2015..2022)
        parsed = _parse_monthly_matrix_sheet(df_sheet, label)
        if parsed is not None and not parsed.empty:
            _print_summary_entry(
                label,
                ["hour", "slot", "day_1..day_31"],
                len(df_sheet),
                _format_date_range(parsed["timestamp_ist"]),
                f"Parsed monthly Rs/kWh matrix -> {len(parsed):,} hourly rows",
            )
            parsed_frames.append(parsed)
            continue

        _print_summary_entry(
            label,
            df_sheet.columns,
            len(df_sheet),
            "N/A",
            "Skipped (summary/metadata sheet without hourly IEX series)",
        )
    return parsed_frames


def _inspect_and_parse_csv(
    source_obj: Path | io.BytesIO, label: str
) -> list[pd.DataFrame]:
    df = pd.read_csv(source_obj)
    parsed = _parse_standard_table(df, label)
    if parsed is None or parsed.empty:
        parsed = _parse_snapshot_sheet(df, label)
    if parsed is not None and not parsed.empty:
        _print_summary_entry(
            label,
            df.columns,
            len(df),
            _format_date_range(parsed["timestamp_ist"]),
            f"Parsed CSV -> {len(parsed):,} hourly rows",
        )
        return [parsed]
    _print_summary_entry(label, df.columns, len(df), "N/A", "Skipped (no IEX columns)")
    return []


def _inspect_and_parse_dta(
    source_obj: Path | io.BytesIO, label: str
) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    df = pd.read_stata(source_obj)
    daily_ctx = _parse_stata_daily_context(df, label)
    if daily_ctx is not None and not daily_ctx.empty:
        iex_info = (
            f"IEX segments={df['IEX'].value_counts().to_dict()}"
            if "IEX" in df.columns
            else "DAM"
        )
        d_range = f"{daily_ctx['date'].min()} -> {daily_ctx['date'].max()}"
        _print_summary_entry(
            label,
            df.columns,
            len(df),
            d_range,
            f"Parsed Stata daily context separately ({iex_info}) -> {len(daily_ctx):,} daily rows (excluded from hourly benchmark)",
        )
        return [], [daily_ctx]
    _print_summary_entry(label, df.columns, len(df), "N/A", "Skipped (no IEX columns)")
    return [], []


def ingest_market_files() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scan workspace files, parse genuine hourly market data and separate daily context."""
    files = discover_raw_files()
    print(f"\n=== Workspace Data File Discovery ({len(files)} file(s) found) ===")
    all_frames: list[pd.DataFrame] = []
    daily_frames: list[pd.DataFrame] = []

    for path in files:
        rel_label = str(path.relative_to(WORKSPACE_ROOT))
        ext = path.suffix.lower()
        try:
            if ext in {".xlsx", ".xls"}:
                all_frames.extend(_inspect_and_parse_excel(path, rel_label))
            elif ext == ".csv":
                all_frames.extend(_inspect_and_parse_csv(path, rel_label))
            elif ext == ".dta":
                h_list, d_list = _inspect_and_parse_dta(path, rel_label)
                all_frames.extend(h_list)
                daily_frames.extend(d_list)
            elif ext == ".zip":
                with zipfile.ZipFile(path, "r") as zf:
                    for member in zf.namelist():
                        if member.endswith("/"):
                            continue
                        m_ext = Path(member).suffix.lower()
                        if m_ext not in SUPPORTED_EXTS:
                            continue
                        buf = io.BytesIO(zf.read(member))
                        m_label = f"{rel_label}!{member}"
                        if m_ext in {".xlsx", ".xls"}:
                            all_frames.extend(_inspect_and_parse_excel(buf, m_label))
                        elif m_ext == ".csv":
                            all_frames.extend(_inspect_and_parse_csv(buf, m_label))
                        elif m_ext == ".dta":
                            h_list, d_list = _inspect_and_parse_dta(buf, m_label)
                            all_frames.extend(h_list)
                            daily_frames.extend(d_list)
        except Exception as exc:
            logger.warning("Failed reading %s: %s", rel_label, exc)

    if not all_frames:
        raise RuntimeError("No valid hourly IEX market rows found in workspace.")

    raw_combined = pd.concat(all_frames, ignore_index=True)
    raw_combined["non_null_metrics"] = raw_combined[
        [
            "purchase_bid_mw",
            "sell_bid_mw",
            "mcv_mw",
            "final_scheduled_vol_mw",
            "mcp_rs_mwh",
            "weighted_mcp_rs_mwh",
        ]
    ].notna().sum(axis=1)

    # Sort so highest priority & richest row per timestamp_ist comes last -> keep="last"
    raw_combined = raw_combined.sort_values(
        by=["timestamp_ist", "source_priority", "non_null_metrics", "source_file"],
        ascending=[True, True, True, True],
    )
    deduped = raw_combined.drop_duplicates(subset=["timestamp_ist"], keep="last").copy()
    deduped = deduped.drop(columns=["non_null_metrics", "source_priority"]).sort_values(
        "timestamp_ist"
    )
    deduped = deduped.reset_index(drop=True)

    # Clean non-physical values (negative bids/volumes/prices if any)
    for col in ["purchase_bid_mw", "sell_bid_mw", "mcv_mw", "final_scheduled_vol_mw"]:
        deduped.loc[deduped[col] < 0, col] = np.nan
    deduped.loc[deduped["mcp_rs_mwh"] < 0, "mcp_rs_mwh"] = np.nan

    # Derived market tightness features
    deduped["bid_ratio"] = deduped["purchase_bid_mw"] / deduped["sell_bid_mw"].replace(
        0, np.nan
    )
    deduped["net_demand_surplus_mw"] = (
        deduped["purchase_bid_mw"] - deduped["sell_bid_mw"]
    )
    deduped["clearing_rate"] = deduped["mcv_mw"] / deduped["purchase_bid_mw"].replace(
        0, np.nan
    )
    daily_ctx_df = (
        pd.concat(daily_frames, ignore_index=True) if daily_frames else pd.DataFrame()
    )
    return deduped, daily_ctx_df


def _fetch_open_meteo_chunk(
    url: str,
    params: dict[str, str],
    city_names: list[str],
) -> pd.DataFrame:
    resp = requests.get(url, params=params, timeout=45)
    resp.raise_for_status()
    payload = resp.json()
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list) or len(payload) != len(city_names):
        raise ValueError("Open-Meteo did not return all requested cities")

    city_frames: list[pd.DataFrame] = []
    for city, item in zip(city_names, payload):
        hourly = item.get("hourly", {})
        if not hourly or "time" not in hourly:
            continue
        df_c = pd.DataFrame({"timestamp_ist": _to_ist_series(pd.Series(hourly["time"]))})
        for var in WEATHER_VARS:
            if var in hourly:
                df_c[f"{city}_{var}"] = pd.to_numeric(hourly[var], errors="coerce")
        city_frames.append(df_c)

    if not city_frames:
        return pd.DataFrame()

    merged = city_frames[0]
    for df_c in city_frames[1:]:
        merged = merged.merge(df_c, on="timestamp_ist", how="outer")
    return merged


def fetch_open_meteo_weather(target_timestamps: pd.Series) -> pd.DataFrame:
    """Fetch hourly IST weather from Open-Meteo Archive & Forecast APIs for 5 cities."""
    unique_ts = pd.Series(sorted(target_timestamps.dropna().unique()), name="timestamp_ist")
    min_date = unique_ts.min().date()
    max_date = unique_ts.max().date()
    today_ist = pd.Timestamp.now(tz=IST_TZ).date()

    city_names = list(CITIES.keys())
    lats = ",".join(str(CITIES[c][0]) for c in city_names)
    lons = ",".join(str(CITIES[c][1]) for c in city_names)
    hourly_str = ",".join(WEATHER_VARS)

    cached_df = pd.DataFrame()
    dates_to_fetch: list = sorted({t.date() for t in unique_ts})
    if WEATHER_CACHE_PARQUET.exists():
        try:
            cached_df = pd.read_parquet(WEATHER_CACHE_PARQUET)
            cached_df["timestamp_ist"] = _to_ist_series(cached_df["timestamp_ist"])
            cached_ts_set = set(cached_df["timestamp_ist"].dropna())
            missing_ts = [t for t in unique_ts if t not in cached_ts_set]
            if not missing_ts:
                logger.info(
                    "Loaded full Open-Meteo weather coverage from cache (%d rows).",
                    len(cached_df),
                )
                return cached_df
            dates_to_fetch = sorted({t.date() for t in missing_ts})
            logger.info(
                "Weather cache covers %d/%d timestamps; fetching %d missing date(s) (%s -> %s).",
                len(unique_ts) - len(missing_ts),
                len(unique_ts),
                len(dates_to_fetch),
                dates_to_fetch[0],
                dates_to_fetch[-1],
            )
        except Exception as exc:
            logger.warning("Could not read weather cache: %s", exc)
            cached_df = pd.DataFrame()

    fetch_min_date = dates_to_fetch[0]
    fetch_max_date = dates_to_fetch[-1]

    chunks: list[pd.DataFrame] = []
    # Archive API works cleanly up to a few days before today; use Forecast API for recent/today
    archive_cutoff = min(fetch_max_date, today_ist - pd.Timedelta(days=3).to_pytimedelta())

    if fetch_min_date <= archive_cutoff:
        cur_start = pd.Timestamp(fetch_min_date)
        end_limit = pd.Timestamp(archive_cutoff)
        while cur_start <= end_limit:
            cur_end = min(cur_start + pd.DateOffset(years=2) - pd.Timedelta(days=1), end_limit)
            params = {
                "latitude": lats,
                "longitude": lons,
                "start_date": cur_start.strftime("%Y-%m-%d"),
                "end_date": cur_end.strftime("%Y-%m-%d"),
                "hourly": hourly_str,
                "timezone": IST_TZ,
            }
            for attempt in range(4):
                try:
                    logger.info(
                        "Fetching Open-Meteo archive weather: %s -> %s",
                        params["start_date"],
                        params["end_date"],
                    )
                    df_chunk = _fetch_open_meteo_chunk(
                        "https://archive-api.open-meteo.com/v1/archive",
                        params,
                        city_names,
                    )
                    if not df_chunk.empty:
                        chunks.append(df_chunk)
                    time.sleep(2.0)
                    break
                except requests.HTTPError as exc:
                    status = exc.response.status_code if exc.response is not None else None
                    if attempt == 3:
                        logger.warning(
                            "Open-Meteo archive chunk %s..%s failed: %s",
                            params["start_date"],
                            params["end_date"],
                            exc,
                        )
                    else:
                        wait_s = 10.0 * (attempt + 1) if status == 429 else 2.0 * (attempt + 1)
                        time.sleep(wait_s)
                except Exception as exc:
                    if attempt == 3:
                        logger.warning(
                            "Open-Meteo archive chunk %s..%s failed: %s",
                            params["start_date"],
                            params["end_date"],
                            exc,
                        )
                    else:
                        time.sleep(2.0 * (attempt + 1))
            cur_start = cur_end + pd.Timedelta(days=1)

    if fetch_max_date > archive_cutoff:
        fc_start = max(fetch_min_date, archive_cutoff + pd.Timedelta(days=1))
        params = {
            "latitude": lats,
            "longitude": lons,
            "start_date": fc_start.strftime("%Y-%m-%d"),
            "end_date": fetch_max_date.strftime("%Y-%m-%d"),
            "hourly": hourly_str,
            "timezone": IST_TZ,
        }
        try:
            logger.info(
                "Fetching Open-Meteo forecast/recent weather: %s -> %s",
                params["start_date"],
                params["end_date"],
            )
            df_fc = _fetch_open_meteo_chunk(
                "https://api.open-meteo.com/v1/forecast", params, city_names
            )
            if not df_fc.empty:
                chunks.append(df_fc)
        except Exception as exc:
            logger.warning("Open-Meteo forecast API failed: %s", exc)

    if chunks:
        weather_df = pd.concat(chunks, ignore_index=True)
        if not cached_df.empty:
            weather_df = pd.concat([cached_df, weather_df], ignore_index=True)
        weather_df = (
            weather_df.drop_duplicates(subset=["timestamp_ist"], keep="last")
            .sort_values("timestamp_ist")
            .reset_index(drop=True)
        )
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        weather_df.to_parquet(WEATHER_CACHE_PARQUET, index=False)
        return weather_df

    if not cached_df.empty:
        logger.warning("Using partial weather cache due to API fetch failure.")
        return cached_df

    logger.warning("Open-Meteo unavailable (offline?); returning empty weather frame.")
    return pd.DataFrame({"timestamp_ist": unique_ts})


def add_aggregate_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute cross-city aggregate weather and degree-day demand proxies."""
    temp_cols = [f"{c}_temperature_2m" for c in CITIES if f"{c}_temperature_2m" in df.columns]
    hum_cols = [
        f"{c}_relative_humidity_2m"
        for c in CITIES
        if f"{c}_relative_humidity_2m" in df.columns
    ]
    wind_cols = [f"{c}_wind_speed_10m" for c in CITIES if f"{c}_wind_speed_10m" in df.columns]
    solar_cols = [
        f"{c}_shortwave_radiation"
        for c in CITIES
        if f"{c}_shortwave_radiation" in df.columns
    ]

    if temp_cols:
        df["temp_mean_5cities"] = df[temp_cols].mean(axis=1)
        df["temp_max_5cities"] = df[temp_cols].max(axis=1)
        # Cooling Degree Days (base 24C) & Heating Degree Days (base 18C)
        df["cdd_5cities"] = (df["temp_mean_5cities"] - 24.0).clip(lower=0.0)
        df["hdd_5cities"] = (18.0 - df["temp_mean_5cities"]).clip(lower=0.0)
    if hum_cols:
        df["humidity_mean_5cities"] = df[hum_cols].mean(axis=1)
    if wind_cols:
        df["wind_mean_5cities"] = df[wind_cols].mean(axis=1)
    if solar_cols:
        df["solar_mean_5cities"] = df[solar_cols].mean(axis=1)
    return df


def fetch_power_news_sentiment() -> pd.DataFrame:
    """Fetch power-market headlines from Google News RSS and compute daily VADER scores."""
    analyzer = SentimentIntensityAnalyzer()
    records: list[dict[str, object]] = []
    seen_titles: set[str] = set()

    for query in NEWS_QUERIES:
        url = "https://news.google.com/rss/search"
        params = {"q": query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"}
        try:
            resp = requests.get(
                url,
                params=params,
                timeout=12,
                headers={"User-Agent": "Mozilla/5.0 (PowerDeskSignalEngine/1.0)"},
            )
            resp.raise_for_status()
            feed = feedparser.parse(resp.content)
            for entry in feed.entries:
                title = str(entry.get("title", "")).strip()
                if not title:
                    continue
                norm_title = title.lower()
                if norm_title in seen_titles:
                    continue
                seen_titles.add(norm_title)

                pub_raw = entry.get("published") or entry.get("updated")
                pub_dt = pd.to_datetime(pub_raw, utc=True, errors="coerce")
                if pd.isna(pub_dt):
                    continue
                pub_ist_date = pub_dt.tz_convert(IST_TZ).date()

                score = analyzer.polarity_scores(title)["compound"]
                records.append(
                    {
                        "date": pub_ist_date,
                        "title": title,
                        "compound": float(score),
                    }
                )
        except Exception as exc:
            logger.warning("Google News RSS query failed (%s): %s", query, exc)

    empty_cols = [
        "date",
        "news_volume",
        "news_sentiment_mean",
        "news_sentiment_min",
        "news_sentiment_max",
    ]
    cached_daily = pd.DataFrame(columns=empty_cols)
    if NEWS_CACHE_PARQUET.exists():
        try:
            cached_daily = pd.read_parquet(NEWS_CACHE_PARQUET)
            if not cached_daily.empty and "date" in cached_daily.columns:
                cached_daily["date"] = pd.to_datetime(
                    cached_daily["date"], errors="coerce"
                ).dt.date
                cached_daily = cached_daily.dropna(subset=["date"])
        except Exception as exc:
            logger.warning("Could not read news cache (%s): %s", NEWS_CACHE_PARQUET, exc)
            cached_daily = pd.DataFrame(columns=empty_cols)

    if not records:
        if not cached_daily.empty:
            logger.info(
                "Using cached Google News sentiment (%d IST dates from %s).",
                len(cached_daily),
                NEWS_CACHE_PARQUET,
            )
            return cached_daily.sort_values("date").reset_index(drop=True)
        logger.warning(
            "No Google News RSS headlines fetched (offline or empty feed); "
            "falling back to zero news volume and neutral sentiment."
        )
        return pd.DataFrame(columns=empty_cols)

    news_df = pd.DataFrame(records)
    daily = (
        news_df.groupby("date", as_index=False)
        .agg(
            news_volume=("compound", "count"),
            news_sentiment_mean=("compound", "mean"),
            news_sentiment_min=("compound", "min"),
            news_sentiment_max=("compound", "max"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    if not cached_daily.empty:
        daily = (
            pd.concat([cached_daily, daily], ignore_index=True)
            .drop_duplicates(subset=["date"], keep="last")
            .sort_values("date")
            .reset_index(drop=True)
        )
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(NEWS_CACHE_PARQUET, index=False)
    logger.info(
        "Fetched %d unique power-market headlines across %d IST dates.",
        len(news_df),
        len(daily),
    )
    return daily


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add IST calendar, Indian holiday, season, and cyclical encodings."""
    ts = df["timestamp_ist"]
    df["date"] = ts.dt.date
    df["year"] = ts.dt.year.astype("int16")
    df["month"] = ts.dt.month.astype("int8")
    df["day"] = ts.dt.day.astype("int8")
    df["hour"] = ts.dt.hour.astype("int8")
    df["day_of_week"] = ts.dt.day_of_week.astype("int8")
    df["day_of_year"] = ts.dt.day_of_year.astype("int16")
    df["week_of_year"] = ts.dt.isocalendar().week.astype("int16")
    df["quarter"] = ts.dt.quarter.astype("int8")
    df["is_weekend"] = (df["day_of_week"] >= 5).astype("int8")

    years = sorted(df["year"].unique().tolist())
    in_holidays = holidays.country_holidays("IN", years=years)
    df["is_india_holiday"] = df["date"].isin(in_holidays).astype("int8")

    # Indian power-sector meteorological seasons
    season_map = {
        12: "Winter",
        1: "Winter",
        2: "Winter",
        3: "Summer",
        4: "Summer",
        5: "Summer",
        6: "Monsoon",
        7: "Monsoon",
        8: "Monsoon",
        9: "Monsoon",
        10: "Post-Monsoon",
        11: "Post-Monsoon",
    }
    df["season_india"] = df["month"].map(season_map)

    # Power-desk time-of-day load buckets (IST)
    conditions = [
        (df["hour"] >= 0) & (df["hour"] < 6),
        (df["hour"] >= 6) & (df["hour"] < 10),
        (df["hour"] >= 10) & (df["hour"] < 17),
        (df["hour"] >= 17) & (df["hour"] < 23),
    ]
    choices = ["Off-Peak", "Morning-Peak", "Solar-Hours", "Evening-Peak"]
    df["tod_bucket"] = np.select(conditions, choices, default="Off-Peak")

    # Cyclical features
    df["hour_sin"] = np.sin(2.0 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * df["hour"] / 24.0)
    df["dow_sin"] = np.sin(2.0 * np.pi * df["day_of_week"] / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * df["day_of_week"] / 7.0)
    df["doy_sin"] = np.sin(2.0 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * df["day_of_year"] / 365.25)
    return df


def run_ingest() -> pd.DataFrame:
    """Execute the full ingestion pipeline and save data/processed/market_hourly.parquet."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    market_df, daily_ctx_df = ingest_market_files()
    if not daily_ctx_df.empty:
        daily_ctx_df.to_parquet(DAILY_CONTEXT_PARQUET, index=False)
        logger.info(
            "Saved separate daily .dta context (DAM + GDAM, native MWh/day units): %s %s",
            DAILY_CONTEXT_PARQUET,
            daily_ctx_df.shape,
        )
    logger.info(
        "Deduplicated hourly market table: %d rows (%s -> %s)",
        len(market_df),
        market_df["timestamp_ist"].min(),
        market_df["timestamp_ist"].max(),
    )

    weather_df = fetch_open_meteo_weather(market_df["timestamp_ist"])
    if not weather_df.empty and len(weather_df.columns) > 1:
        market_df = market_df.merge(weather_df, on="timestamp_ist", how="left")
    market_df = add_aggregate_weather_features(market_df)

    market_df = add_calendar_features(market_df)

    news_daily = fetch_power_news_sentiment()
    if not news_daily.empty:
        market_df = market_df.merge(news_daily, on="date", how="left")
    else:
        market_df["news_volume"] = 0
        market_df["news_sentiment_mean"] = 0.0
        market_df["news_sentiment_min"] = 0.0
        market_df["news_sentiment_max"] = 0.0

    market_df["news_volume"] = market_df["news_volume"].fillna(0).astype("int32")
    for scol in ["news_sentiment_mean", "news_sentiment_min", "news_sentiment_max"]:
        market_df[scol] = market_df[scol].fillna(0.0).astype("float64")
    market_df["has_news"] = (market_df["news_volume"] > 0).astype("int8")

    # Store date as string/ISO in parquet for broad compatibility, keep timestamp_ist tz-aware
    market_df["date"] = market_df["date"].astype(str)
    market_df = market_df.sort_values("timestamp_ist").reset_index(drop=True)
    market_df.to_parquet(OUTPUT_PARQUET, index=False)

    print("\n=== Unified Market Hourly Output ===")
    print(f"Saved: {OUTPUT_PARQUET}")
    print(f"Shape: {market_df.shape}")
    print(
        f"Start (IST): {market_df['timestamp_ist'].min()} | "
        f"End (IST): {market_df['timestamp_ist'].max()}"
    )
    print(
        "Granularity breakdown:",
        market_df["granularity"].value_counts().to_dict(),
    )
    return market_df


if __name__ == "__main__":
    run_ingest()
