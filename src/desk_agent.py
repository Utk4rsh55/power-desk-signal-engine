"""Local tool selection for Power Desk. Every figure comes from the selected run."""
from functools import lru_cache
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from src.verification import ACTUAL, PRICE, REF, score

# Small, inspectable intent training set. Prices are never used to train this classifier.
EXAMPLES = {
    "accuracy": ["how good is my model", "is the forecast accurate", "did we beat the reference",
                 "compare predictions to actual prices", "how well did we do", "check accuracy",
                 "evaluate forecast errors", "what was the mae rmse mape", "worst miss",
                 "model vs baseline", "verify predictions", "actual iex price", "performance",
                 "is this a good prediction", "was my forecast correct", "are my values good"],
    "drivers": ["why did prices rise", "explain this forecast", "why is the price high",
                "what drove this prediction", "which features matter", "why did the price fall",
                "show drivers", "shap explanation", "weather impact", "why this prediction"],
    "peak": ["highest price hour", "when is the peak", "most expensive hours", "peak demand",
             "maximum price", "top forecast hours", "high price"],
    "low": ["lowest price hour", "minimum forecast", "when is power cheapest", "cheap hours",
            "price trough", "least expensive hour", "cheapest time"],
    "watch": ["what hours should i watch", "is the signal strong", "watchlist", "uncertainty",
              "how confident are you", "what is the risk", "strongest signals", "confidence range"],
    "movement": ["will prices rise or fall", "price direction", "how much will prices change",
                 "forecast summary", "which hour has the biggest change", "outlook for tomorrow",
                 "why do forecast and reference overlap", "rise or fall", "price prediction",
                 "show hourly forecast", "what is the price", "trader brief"]
}


@lru_cache(maxsize=1)
def router():
    questions = [(q, label) for label, items in EXAMPLES.items() for q in items]
    return make_pipeline(TfidfVectorizer(ngram_range=(1,2), stop_words="english"),
                         LinearSVC(class_weight="balanced", random_state=42)).fit(
                             [q for q,_ in questions], [label for _,label in questions])


def parse_hour(question):
    question = re.sub(r"\b24\s+hours?\b", "", question.lower())
    match = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", question)
    if not match:
        return None
    hour, minute, suffix = match.groups()
    hour = int(hour)
    if minute not in (None, "00") or (suffix and not 1 <= hour <= 12) or hour > 23:
        raise ValueError("Use an hour on the clock, for example 19:00 IST or 7 pm.")
    return hour % 12 + 12*(suffix=="pm") if suffix else hour


def brief(day):
    delta = day[PRICE] - day[REF]
    peak, low = int(day[PRICE].argmax()), int(day[PRICE].argmin())
    watch = np.flatnonzero(day.status.eq("Watch").to_numpy())
    if day.status.eq("Uncalibrated").any():
        status = "No matching calibration is available."
    elif len(watch):
        status = "Watch " + ", ".join(f"{h:02d}:00" for h in watch) + " IST."
    else:
        status = "No change exceeds the historical error threshold."
    return (f"Peak ₹{day[PRICE].iloc[peak]:,.2f} at {peak:02d}:00 and low ₹{day[PRICE].iloc[low]:,.2f} "
            f"at {low:02d}:00 IST. Average absolute change from the reference is ₹{delta.abs().mean():,.2f}/MWh. "
            + status)


def verdict(day):
    if ACTUAL not in day:
        return "Actual prices are pending. Verify this run against IEX before judging accuracy."
    stats = score(day)
    margin = stats["Reference MAE"] - stats["MAE"]
    relation = "lower" if margin > 0 else "higher"
    gap = f"₹{abs(margin):,.2f}/MWh {relation} than" if margin else "equal to"
    hour = int((day[PRICE]-day[ACTUAL]).abs().argmax())
    return (f"Model MAE was ₹{stats['MAE']:,.2f}/MWh, {gap} the reference MAE of "
            f"₹{stats['Reference MAE']:,.2f}/MWh. The model was closer in {stats['Hours won']} of 24 hours. "
            f"The largest miss was at {hour:02d}:00 IST. One day cannot establish long-term accuracy.")


_RISE_TERMS = ("rise", "rose", "rising", "increase", "increased", "higher", "spike", "jump", "surge")
_FALL_TERMS = ("fall", "fell", "falling", "drop", "dropped", "decrease", "decreased", "lower", "dip", "decline")


def _pick_directional_hour(day, question):
    """Select an hour matching requested rise/fall intent rather than blind max(|delta|)."""
    delta = (day[PRICE] - day[REF]).to_numpy(dtype=float)
    ql = question.lower()
    wants_rise = any(re.search(rf"\b{w}\b", ql) for w in _RISE_TERMS)
    wants_fall = any(re.search(rf"\b{w}\b", ql) for w in _FALL_TERMS)
    if wants_rise and not wants_fall:
        pos = np.flatnonzero(delta > 0)
        if len(pos):
            return int(pos[np.argmax(delta[pos])]), None
        return None, "No forecast hour rises above the reference price on this delivery day."
    if wants_fall and not wants_rise:
        neg = np.flatnonzero(delta < 0)
        if len(neg):
            return int(neg[np.argmin(delta[neg])]), None
        return None, "No forecast hour falls below the reference price on this delivery day."
    return int(np.abs(delta).argmax()), None


def answer(question, day):
    """Route locally, inspect the run, and choose the relevant hour and supporting evidence."""
    q = question.strip()
    model = router()
    if not model[0].transform([q]).nnz:
        return "Help", "Ask about accuracy, price changes, watch hours, peak, low or forecast drivers."
    intent = model.predict([q])[0]
    try:
        hour = parse_hour(q)
    except ValueError as exc:
        return "Help", str(exc)
    if intent == "accuracy" and (hour is None or ACTUAL not in day):
        return "Accuracy", verdict(day)
    if hour is None:
        if intent == "movement":
            return "Daily outlook", brief(day)
        if intent == "watch":
            return "Watchlist", brief(day) + " Watch compares predicted change to typical hourly errors, not a probability."
        if intent == "peak":
            hour = int(day[PRICE].argmax())
        elif intent == "low":
            hour = int(day[PRICE].argmin())
        else:
            hour, note = _pick_directional_hour(day, q)
            if note is not None:
                return intent.title(), note + " " + brief(day)
    row = day.iloc[hour]
    change = row[PRICE] - row[REF]
    direction = getattr(row, "direction", "No-signal")
    confidence = getattr(row, "confidence_tier", "Low")
    text = (f"{hour:02d}:00 IST · Forecast ₹{row[PRICE]:,.2f}/MWh versus reference ₹{row[REF]:,.2f}/MWh "
            f"({change:+,.2f}). Direction: {direction} · {row.status} (Confidence: {confidence}).")
    if ACTUAL in day:
        text += f" Actual ₹{row[ACTUAL]:,.2f}. Absolute error ₹{abs(row[PRICE]-row[ACTUAL]):,.2f}/MWh."
    if "lower_rs_mwh" in row and pd.notna(row.lower_rs_mwh):
        text += f" Historical error range ₹{row.lower_rs_mwh:,.2f}–{row.upper_rs_mwh:,.2f}/MWh."
    if intent == "drivers":
        if {"driver_1", "impact_1"}.issubset(day.columns):
            impacts = [f"{row[f'driver_{i}'].replace('_',' ')} ({row[f'impact_{i}']:+,.2f})" for i in (1,2,3)]
            text += " Top adjustment drivers in ₹/MWh include " + ", ".join(impacts) + "."
        elif "key_drivers" in row and row.key_drivers != "Not available":
            text += f" Top adjustment drivers in ₹/MWh include {row.key_drivers}."
    return intent.title(), text
