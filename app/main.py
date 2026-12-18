"""Day-ahead forecasts, signals and historical replay. Run with streamlit run app/main.py."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.trader_agent import MarketSignalEngine
from src import desk_agent, verification
import sqlite3
from src.evaluate import MODELS, FOUNDATION, VERIFICATION, historical_replay, november_replay, sliced_summary, summary

A = ROOT / "artifacts"
STUDY = A / "study"
DATA = ROOT / "data" / "processed"
T, Y = "timestamp_ist", "mcp_rs_mwh"
TZ = "Asia/Kolkata"
LABELS = {**MODELS, "latest": "Same hour", "lag48": "48 h persistence", Y: "Observed"}
COLORS = dict(zip(LABELS.values(), ["#08796b", "#3056bc", "#c05821", "#93751c", "#73849a", "#172b44"]))
TITLE = "Power Desk — Day-ahead electricity prices and market signals"
st.set_page_config(page_title=TITLE, layout="wide")
st.title("Power Desk")
st.write(TITLE.split(" — ")[1])
st.caption("IEX DAY-AHEAD MARKET   /   Day-ahead research   /   Asia/Kolkata (IST)   /   ₹ per MWh")


@st.cache_data(show_spinner=False)
def read_file(path, modified):
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return pd.read_parquet(path)


def load(name, folder):
    path = folder / name
    return read_file(path, path.stat().st_mtime_ns)


def plot(fig, title, key, unit="₹/MWh", height=340):
    fig.update_layout(title=title, height=height, template="plotly_white",
                      margin=dict(l=12, r=16, b=15, t=58), yaxis_title=unit,
                      legend=dict(orientation="h", title_text="", y=-.22),
                      font=dict(color="#243856"), hovermode="closest")
    st.plotly_chart(fig, key=key, theme=None, width="stretch")


def lines(frame, title, key):
    fig = px.line(frame.rename(columns=LABELS), color_discrete_map=COLORS, markers=len(frame)<=31)
    fig.update_traces(connectgaps=False)
    plot(fig, title, key)


def table(df):
    st.dataframe(df.round({k: 3 for k in df.select_dtypes('number')}), hide_index=True, width="stretch")


@st.cache_data(show_spinner="Training the example model on simulated history…")
def example_day():
    from src.demo import run_demo
    return run_demo()


def ask_agent(day, key):
    st.write(desk_agent.brief(day))
    st.caption("A local text classifier selects the analysis. Prices, errors and feature contributions "
               "come directly from this run. Ask one question at a time. No trades are placed.")
    with st.form("agent_" + key):
        question = st.text_input("Ask the Desk Agent", placeholder="Why did the price rise at 19:00?",
                                 max_chars=180, key="question_"+key)
        submit = st.form_submit_button("Ask agent")
    if submit and question.strip():
        tool, result = desk_agent.answer(question, day)
        st.write(f"**{tool}**")
        st.write(result)
    st.caption("Try “Which hours should I watch?”, “When is power cheapest?” or “Did we beat the reference?”")


def public_demo():
    st.subheader("Day-ahead forecasting · Offline example")
    st.info("All prices and weather on this page are simulated. Real IEX results are documented "
            "in the README. Restore the local research bundle for the full dashboard.")
    day = example_day()
    st.write("LightGBM learns how much prices change from a recent same-hour reference. "
             "The last day is held back until all 24 forecasts have been made.")
    a, b, c = st.columns(3)
    a.metric("Simulated delivery", day[T].iloc[0].strftime("%d %b %Y"))
    b.metric("Forecast MAE · ₹/MWh", f"{(day.forecast_rs_mwh-day.actual_rs_mwh).abs().mean():,.2f}")
    c.metric("Reference MAE · ₹/MWh", f"{(day.reference_rs_mwh-day.actual_rs_mwh).abs().mean():,.2f}")
    curve = day.set_index(day[T].dt.strftime("%H:%M").rename("Hour IST"))
    lines(curve[["actual_rs_mwh","forecast_rs_mwh","reference_rs_mwh"]].rename(
        columns={"actual_rs_mwh":"Simulated price","forecast_rs_mwh":"Forecast",
                 "reference_rs_mwh":"Same-hour reference"}), "One synthetic delivery day", "demo_day")
    st.download_button("Download synthetic example", day.to_csv(index=False).encode("utf-8-sig"),
                       "synthetic_forecast.csv", "text/csv")
    hour = st.slider("Inspect simulated forecast hour IST", 0, 23, 19)
    row = day.iloc[hour]
    st.write(f"**{hour:02d}:00 IST · {row.direction} · {row.status} (Confidence: {row.confidence_tier})**  "
             f"Change ₹{row.change_rs_mwh:+,.0f}/MWh · Range ₹{row.lower_rs_mwh:,.0f}–{row.upper_rs_mwh:,.0f}/MWh")
    st.caption("The watchlist flags changes exceeding the 80th percentile of absolute errors "
               "for this hour on 45 earlier simulated days.")
    table(day[[T,"scenario","forecast_rs_mwh","actual_rs_mwh","reference_rs_mwh","direction","expected_magnitude","confidence_tier","status","watchlist_flag"]])
    st.write("**Largest simulated adjustment drivers**")
    table(pd.DataFrame([{"Feature":row[f"driver_{i}"].replace("_"," "),
                         "Impact (₹/MWh)":row[f"impact_{i}"]} for i in range(1,4)]))
    st.subheader("Desk Agent · Simulated prices")
    ask_agent(day, "synthetic")
    st.write(desk_agent.verdict(day))


if not (DATA / "market_hourly.parquet").is_file():
    public_demo()
    st.stop()


def overview():
    raw = load("market_hourly.parquet", DATA)
    hourly = raw[raw.granularity.isin(["15min_to_hourly", "hourly"])].set_index(T).sort_index()
    daily = load("market_daily_context.parquet", DATA)
    st.subheader("Market clearing prices")
    st.caption(f"{len(hourly):,} observed hours · {hourly.index.min():%d %b %Y} – "
               f"{hourly.index.max():%d %b %Y}. IEX quarter-hour blocks aggregated to hours.")
    left, right = st.columns([2, 1])
    dates = left.date_input("Market dates", (pd.Timestamp("2023-09-02").date(), pd.Timestamp("2024-08-31").date()),
                            min_value=hourly.index.min().date(), max_value=hourly.index.max().date())
    freq = right.selectbox("Trend interval", ["Daily", "Weekly", "Monthly"])
    if len(dates)!=2:
        st.info("Choose an end date.")
        return
    view = hourly.loc[str(dates[0]):str(dates[1])]
    if view.empty:
        st.warning("No hourly observations in that range.")
        return
    idx = view.index.tz_localize(None)
    view = view.set_axis(idx)
    cols = st.columns(3)
    cols[0].metric("Mean MCP · ₹/MWh", f"{view[Y].mean():,.2f}")
    cols[1].metric("Observed hours", f"{len(view):,}")
    cols[2].metric("Missing hours", f"{24*((dates[1]-dates[0]).days+1)-len(view):,}")
    trend = view[[Y,"mcv_mw"]].resample({"Daily":"D","Weekly":"W","Monthly":"MS"}[freq]).mean()
    lines(trend[[Y]], freq+" average clearing price", "trend")
    if trend.mcv_mw.notna().any():
        plot(px.bar(trend, y="mcv_mw", color_discrete_sequence=["#08796b"]),
             freq+" mean cleared power", "volume", "MW")
        st.caption(f"Volume available for {view.mcv_mw.count():,} hours. Missing volumes are excluded.")
    else:
        st.info("No volume observations for these dates.")
    a,b = st.columns(2)
    with a:
        pattern = view.groupby([idx.hour,np.where(idx.day_of_week<5,"Weekday","Weekend")])[Y].mean().unstack()
        pattern.index.name = "Hour IST"
        lines(pattern,"Typical price by hour","pattern")
    with b:
        seasons = np.select([idx.month.isin([12,1,2]),idx.month<=5,idx.month<=9],
                            ["Winter","Summer","Monsoon"],"Post-monsoon")
        plot(px.bar(view.groupby(seasons)[Y].mean().rename_axis("Season").reset_index(),x="Season",y=Y,
                    color_discrete_sequence=["#3056bc"]), "Seasonal average", "season")
        st.caption("Winter Dec–Feb · Summer Mar–May · Monsoon Jun–Sep · Post-monsoon Oct–Nov")
    with st.expander("Sources and separate daily context"):
        table(view.groupby(["source_file","granularity"]).size().reset_index(name="Observed hours"))
        st.write(f"Mendeley · {len(daily):,} daily DAM/GDAM records · {daily.date.min()} to {daily.date.max()}. "
                 "Daily energy is in MWh. These rows never supply hourly targets.")
        dates_daily = pd.to_datetime(daily.date).dt.date
        table(daily.loc[dates_daily.between(*dates),["date","iex_segment","totalmcvmwh","mcprsmwh"]])


@st.cache_data(show_spinner="Replaying the frozen LightGBM model…")
def annual_data(version):
    return historical_replay()


def annual():
    paths = [STUDY/"restricted.txt", DATA/"market_features.parquet", DATA/"market_hourly.parquet"]
    return annual_data(tuple(path.stat().st_mtime_ns for path in paths))


def has_benchmark():
    return all(path.is_file() for path in (FOUNDATION/"predictions.csv", FOUNDATION/"comparison.json",
                                           VERIFICATION/"restricted.csv", VERIFICATION/"november_2026.json"))


def choose(key):
    options = ["Sep 2023 – Aug 2024"]
    if has_benchmark():
        options.append("November 2026")
    period = st.radio("Replay period", options, key=key+"_period", horizontal=True)
    recent = period == "November 2026"
    df = november_replay() if recent else annual()[0]
    left, right = st.columns(2)
    first, last = df[T].min().date(), df[T].max().date()
    when = left.date_input("Delivery date", first, min_value=first, max_value=last,
                           key=key+("_nov_date" if recent else "_date"))
    choices = list(MODELS) if recent else ["lightgbm"]
    model = right.selectbox("Model", choices, format_func=MODELS.get, key=key+"_model",
                            disabled=not recent)
    day = df[df[T].dt.date==when].copy()
    if len(day) != 24:
        raise ValueError("Choose one complete delivery day.")
    day.attrs["has_shap"] = (not recent) and (model == "lightgbm")
    origin = day.forecast_origin_ist.iloc[0]
    st.caption(f"Replay cutoff {origin:%d %b %Y %H:%M} IST · Latest input hour 10:00 IST")
    return day, model


def new_forecast():
    from src.forecast import BIDS, WEATHER, as_ist, forecast as predict, hourly_market, read_market
    from src.market_feed import fetch_market, news_context
    from src.trader_agent import watchlist

    st.subheader("Predict a delivery day")
    source = st.radio("Market history", ["Offline demo", "Fetch from IEX", "Upload CSV or XLSX"],
                      horizontal=True, key="history_source")
    demo, auto = source == "Offline demo", source == "Fetch from IEX"
    market = None
    today = pd.Timestamp.now(tz=TZ)
    last = (today + pd.Timedelta(days=int(today.hour >= 11))).date()
    if demo:
        delivery = pd.Timestamp("2024-09-01").date()
        st.caption("1 September 2024 · Saved market and weather history · No network needed")
    else:
        if not auto:
            market = st.file_uploader("Hourly or 15-minute IEX history", type=["csv", "xlsx"])
        delivery = st.date_input("Delivery date IST", last, key="new_delivery", max_value=last)
        start = delivery - pd.Timedelta(days=14)
        end = delivery - pd.Timedelta(days=1)
        st.caption(f"Required history · {start:%d %b %Y} – {end:%d %b %Y} IST · 14 consecutive days")
    full = st.checkbox("All 24 prior-day DAM prices were published by 11:00 IST", value=False,
                       help="Use only if you verified publication by the cutoff. Otherwise leave unchecked.")
    case = "published" if full else "restricted"
    online = auto
    news = False
    if auto:
        st.caption("On request, fetch 1,344 IEX market blocks and use Open-Meteo for missing weather. "
                   "Only public dates, weather variables and city coordinates are requested.")
    elif not demo:
        online = st.checkbox("Allow Open-Meteo to supply missing weather")
    if not demo:
        news = st.checkbox("Include recent electricity headlines from Google News")
    with st.expander("Input format and forecast cutoff"):
        st.write("Use an IEX DAM snapshot or timestamp_ist, mcp_rs_mwh, purchase_bid_mw, sell_bid_mw "
                 "and mcv_mw. The default uses history through the previous day's 10:00 hour. "
                 "The full-curve option uses prices through 23:00. Weather always stops at 10:00. "
                 "LightGBM training ended 31 August 2023. Revised inputs may differ from the originals.")
    request = (source, delivery, case, online, news, market.file_id if market is not None else None)
    state = st.session_state
    if state.get("desk_request") != request:
        state.pop("desk_result", None)
        state.pop("run_id", None)
        state["desk_request"] = request
    frame = None
    if market is not None:
        try:
            market.seek(0)
            frame = read_market(market)
            times = as_ist(frame[T])
            st.caption(f"File contains {times.normalize().nunique()} day(s) · {len(times):,} rows · "
                       f"{times.min():%d %b %Y %H:%M} to {times.max():%d %b %Y %H:%M} IST")
            hourly_market(frame, as_ist([delivery])[0], case)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            state.pop("desk_result", None)
            st.error(f"Check the upload. {exc}")
            return
    label = "Run demo forecast" if demo else ("Fetch and predict 24 hours" if auto else "Predict 24 hours")
    if not demo:
        st.caption("Forecasts and explanations are saved on this computer for verification. "
                   "Anyone with access to this local dashboard can view saved runs.")
    if st.button(label, key="predict_day", type="primary", disabled=not (demo or auto or market is not None)):
        state.pop("desk_result", None)
        state.pop("run_id", None)
        try:
            with st.spinner("Checking history and preparing hourly forecasts…"):
                if demo:
                    history = load("market_hourly.parquet", DATA)
                    frame = history.loc[history[T] < "2024-09-01", [T,Y]+BIDS+WEATHER].tail(336)
                elif auto:
                    frame = fetch_market(delivery)
                result = watchlist(predict(frame, delivery, case, online, explain=True))
        except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
            st.error(f"Could not generate forecast. {exc}")
            return
        created = pd.Timestamp.now(tz=TZ)
        if not demo:
            try:
                state["run_id"] = verification.save(result, created, source)
            except (sqlite3.Error, ValueError, OSError) as exc:
                st.warning(f"Forecast succeeded but could not be saved. {exc}")
        headlines = []
        if news:
            try:
                headlines = news_context(result.forecast_origin_ist.iloc[0])
            except (OSError, ValueError, TypeError, KeyError):
                headlines = None
        state["desk_result"] = (result, headlines, created)
    if "desk_result" not in state:
        return
    result, headlines, created = state["desk_result"]
    st.write(f"**{delivery} · {case.title()} · 24 hourly predictions**")
    if "run_id" in state:
        st.success(f"Saved run #{state.run_id}. Open Desk Agent to check actual prices and forecast errors.")
    st.caption(f"Generated {created:%d %b %Y %H:%M} IST · Review direction and drivers in Market Signals.")
    curve = result.set_index(result[T].dt.strftime("%H:%M").rename("IST"))
    a,b,c = st.columns(3)
    prices = curve.forecast_rs_mwh
    a.metric("Average · ₹/MWh", f"{prices.mean():,.2f}")
    b.metric(f"Low · {prices.idxmin()} IST", f"{prices.min():,.2f}")
    c.metric(f"Peak · {prices.idxmax()} IST", f"{prices.max():,.2f}")
    fig = go.Figure()
    if "lower_rs_mwh" in curve:
        fig.add_scatter(x=curve.index,y=curve.lower_rs_mwh,line_width=0,showlegend=False,name="Lower")
        fig.add_scatter(x=curve.index,y=curve.upper_rs_mwh,line_width=0,fill="tonexty",
                        fillcolor="rgba(15,118,110,0.12)",name="Historical error range")
    fig.add_scatter(x=curve.index,y=curve.reference_rs_mwh,name="Reference",line_color="#93751c",line_dash="dash")
    fig.add_scatter(x=curve.index,y=prices,name="Forecast",line_color="#08796b",mode="lines+markers")
    plot(fig,"Day-ahead prices and same-hour reference","new_curve")
    table(result[[T,"forecast_rs_mwh","reference_rs_mwh","change_rs_mwh","direction","expected_magnitude","confidence_tier","status","watchlist_flag"]])
    st.download_button("Download forecast and signals", result.to_csv(index=False).encode("utf-8-sig"),
                       f"forecast_{case}_{delivery}.csv","text/csv", on_click="ignore")


def current_signals():
    result, headlines, created = st.session_state["desk_result"]
    stamp = result[T].iloc[0]
    st.subheader(f"Delivery watchlist · {stamp:%d %b %Y}")
    st.caption(f"{result.scenario.iloc[0].title()} LightGBM · {st.session_state.desk_request[0]} · "
               f"Generated {created:%d %b %Y %H:%M} IST · Research only")
    watch = result[result.status == "Watch"]
    if "lower_rs_mwh" in result:
        st.write(f"**{len(watch)} of 24 hours on watch** · "
                 f"{(watch.direction=='Rise').sum()} rising and {(watch.direction=='Fall').sum()} falling "
                 "relative to the same-hour reference.")
        st.caption("Watch means the absolute change exceeds the 80th percentile of historical absolute "
                   "errors for that hour. Smaller moves have no clear signal. These ranges are descriptive, "
                   "not individual probabilities or trading advice.")
    else:
        st.info("No matching prior calibration. Displaying price differences only.")
    hour = st.slider("Inspect forecast hour IST", 0, 23, int(result.change_rs_mwh.abs().argmax()),
                     key="prediction_hour")
    row = result.iloc[hour]
    a,b,c = st.columns(3)
    a.metric(f"{hour:02d}:00 IST · ₹/MWh", f"{row.forecast_rs_mwh:,.2f}")
    b.metric("Same-hour reference", f"{row.reference_rs_mwh:,.2f}")
    c.metric(f"{row.direction} · {row.status} ({row.confidence_tier})",f"{row.change_rs_mwh:+,.2f}",
             f"{row.change_pct:+.2f}%" if pd.notna(row.change_pct) else None)
    if "lower_rs_mwh" in result:
        st.write(f"Historical error range · ₹{row.lower_rs_mwh:,.0f} to ₹{row.upper_rs_mwh:,.0f}/MWh")
    evidence = []
    for label in ("market", "weather"):
        key = label + "_impact"
        if key in row:
            sign = np.sign(row[key] * row.change_rs_mwh)
            agreement = "supports" if sign > 0 else "offsets" if sign < 0 else "is neutral to"
            evidence.append(f"The {label} contribution ({row[key]:+,.0f} ₹/MWh) {agreement} the projected change.")
    if evidence:
        st.caption(" ".join(evidence) +
                   " These grouped contributions overlap the individual features below.")
    st.write("**Largest contributions to the price adjustment**")
    table(pd.DataFrame([{"Feature":row[f"driver_{i}"].replace("_"," "),
                         "Impact (₹/MWh)":row[f"impact_{i}"]} for i in range(1,4)]))
    st.caption("TreeSHAP contributions explain the model adjustment before the zero price floor. "
               "The CSV also includes the base adjustment and remaining contributions.")
    cols = [T,"direction","change_rs_mwh","expected_magnitude","change_pct","confidence_tier","status","watchlist_flag","key_drivers"]
    table(result[cols + [c for c in ("lower_rs_mwh","upper_rs_mwh") if c in result]])
    if st.session_state.desk_request[4]:
        st.write("**Electricity news · 48 hours before cutoff**")
        st.caption("Google News RSS · VADER measures headline tone only. Headlines do not alter prices or signals.")
        if headlines:
            st.write(f"{len(headlines)} unique headlines · Mean sentiment "
                     f"{np.mean([item['sentiment'] for item in headlines]):+.2f}")
            table(pd.DataFrame(headlines))
        else:
            st.info("News feed unavailable." if headlines is None else "No dated headlines in this window.")


def forecast():
    new_forecast()
    with st.expander("Historical replay · Compare forecasts with observations"):
        replay_view()


def replay_view():
    day,n = choose("forecast")
    series = day.set_index(T)[n]
    a,b,c = st.columns(3)
    a.metric("Average · ₹/MWh",f"{series.mean():,.2f}")
    b.metric(f"Low · {series.idxmin():%H:%M} IST",f"{series.min():,.2f}")
    c.metric(f"Peak · {series.idxmax():%H:%M} IST",f"{series.max():,.2f}")
    cols = [n,Y,"latest"] + (["lag48"] if "lag48" in day else [])
    result = day[[T,*cols]].rename(columns=LABELS)
    lines(day.set_index(day[T].dt.strftime("%H:%M").rename("Hour IST"))[cols],
          "Forecast, actual and reference prices", "forecast_curve")
    table(result.assign(timestamp_ist=result[T].dt.strftime("%d %b %Y %H:%M IST")))
    st.download_button("Download hourly CSV",result.to_csv(index=False).encode("utf-8-sig"),
                       f"{n}_{series.index[0]:%Y-%m-%d}.csv","text/csv")


def comparison():
    if has_benchmark():
        st.subheader("November 2026 · Three models and a same-hour baseline")
        recent = november_replay()
        st.dataframe(summary(recent).round(2), width="stretch")
        st.caption("720 delivery hours · 676 non-flat moves · 11:00 IST cutoff. "
                   "LightGBM uses 138 market/weather/calendar features; TimesFM 2.5 ran zero-shot univariate on "
                   "323h of MCP with no exogenous covariates; Kronos-mini is a financial-OHLCV candlestick probe "
                   "(using synthetic hourly OHLC4 from 15-min blocks) rather than a peer IEX baseline. New forecasts use LightGBM.")
        with st.expander("November 2026 sliced error breakdown"):
            table(sliced_summary(recent))
        with st.expander("Compare hourly forecasts"):
            date = st.date_input("November delivery date", recent[T].min().date(),
                                min_value=recent[T].min().date(), max_value=recent[T].max().date())
            day = recent[recent[T].dt.date==date]
            lines(day.set_index(day[T].dt.strftime("%H:%M").rename("IST"))[[*MODELS,Y]],
                  "Same delivery day across models","matched")
    else:
        st.info("Run python -m src.foundation with the November bundle for the optional three-model comparison.")
    if (VERIFICATION/"november_2026.json").is_file():
        with st.expander("November LightGBM results by publication cutoff"):
            report = pd.DataFrame(load("november_2026.json", VERIFICATION)).T
            table(report[["baseline_mae","mae","gain_pct","rmse","direction_pct","days_better"]]
                  .astype(float).rename_axis("Scenario").reset_index())
            st.caption("Published assumes all 24 prior-day prices were available by 11:00 IST.")
    st.subheader("LightGBM replay · September 2023 through August 2024")
    df = annual()[0]
    scores = summary(df)
    st.dataframe(scores.round(2), width="stretch")
    st.caption("MAE and RMSE are in ₹/MWh. MAPE excludes prices below ₹1/MWh. "
               "Direction compares with the latest known same-hour price and excludes flat actual moves. "
               "The same-hour baseline always predicts a flat move.")
    if (STUDY/"ablation.csv").is_file():
        with st.expander("Four chronological validation windows"):
            data = pd.read_csv(STUDY/"ablation.csv")
            st.caption("P = prices, C = calendar, M = market volumes, W = weather. Lower MAE is better.")
            st.dataframe(data.pivot(index=["case","subset"], columns="fold",values="mae").round(2),
                         width="stretch")
    with st.expander("When did the model miss?"):
        error = df.lightgbm - df[Y]
        for label, groups in [("Hour",df[T].dt.hour), ("Month",df[T].dt.month)]:
            series = error.abs().groupby(groups).mean().rename_axis(label).to_frame("MAE")
            lines(series, "Mean absolute error by "+label.lower(), "mae_"+label)
        hours = df[T].dt.hour
        volatility = df.groupby(df[T].dt.date)[Y].transform("std")
        groups = {"Morning 07–10":hours.between(7,10), "Evening 18–21":hours.between(18,21),
                  "Top volatility quartile":volatility >= volatility.quantile(.75)}
        table(pd.DataFrame([{"Period":label, "Hours":mask.sum(), "MAE":error[mask].abs().mean(),
                             "Same-hour MAE":(df.latest-df[Y])[mask].abs().mean()}
                            for label,mask in groups.items()]))
        st.caption("Volatility uses realized daily prices and is available only in retrospect.")
        st.write("**Regime breakdown (Hour Bucket, Day Type, Season, Volatility)**")
        table(sliced_summary(df, models=["lightgbm", "latest", "lag48"]))
        a,b = st.columns(2)
        with a:
            plot(px.histogram(x=error,nbins=80,labels={"x":"Forecast − actual (₹/MWh)"}),
                 "Residual distribution","hist","Hours")
        with b:
            fig = px.scatter(x=df[Y],y=df.lightgbm,opacity=.24,labels={"x":"Observed (₹/MWh)"})
            fig.add_shape(type="line",x0=0,y0=0,x1=df[Y].max(),y1=df[Y].max())
            plot(fig,"Observed vs forecast","scatter","Forecast (₹/MWh)")


def drivers(row):
    values = annual()[1].loc[row[T]].copy()
    base = values.pop("base")
    values["Zero price floor"] = values.pop("floor")
    return base, values.reindex(values.abs().sort_values(ascending=False).index)


def explain():
    st.subheader("LightGBM · Historical price drivers")
    st.caption("TreeSHAP explains adjustments to the same-hour reference. "
               "For new forecasts, see the drivers in Market Signals.")
    df, contributions = annual()
    first, last = df[T].min().date(), df[T].max().date()
    when = st.date_input("Delivery date",first,min_value=first,max_value=last,key="explain_date")
    hour = st.selectbox("Delivery hour IST", range(24), format_func=lambda h:f"{h:02d}:00",key="explain_hour")
    day_rows = df[df[T].dt.date==when]
    if len(day_rows) != 24 or hour >= len(day_rows):
        st.warning("No complete 24-hour delivery day found for the selected date.")
        return
    row = day_rows.iloc[hour]
    base, v = drivers(row)
    st.write(f"**LightGBM · {row[T]:%d %b %Y %H:%M} IST · ₹{row.lightgbm:,.2f}/MWh**")
    names = ["Same hour","Base adjustment",*v.index[:10],"Other impacts","Forecast"]
    fig = go.Figure(go.Waterfall(x=names, y=[row.latest,base,*v.iloc[:10],v.iloc[10:].sum(),0],
                    measure=["absolute"]+["relative"]*12+["total"],
                    increasing_marker_color="#08796b",decreasing_marker_color="#c05821"))
    plot(fig,"How inputs moved this forecast","waterfall",height=510)
    values = contributions.drop(columns=["base","floor"])
    top = values.abs().mean().nlargest(15).sort_values()
    fig = px.bar(x=top.values,y=top.index,orientation="h",color_discrete_sequence=["#08796b"])
    fig.update_xaxes(title="Mean absolute contribution (₹/MWh)")
    plot(fig,"15 largest average contributions · 8,760 hours","importance","",530)
    with st.expander("Distribution of hourly contributions"):
        feature = st.selectbox("Input",top.index[::-1].tolist())
        plot(px.histogram(x=values[feature],nbins=70,labels={"x":"Contribution (₹/MWh)"}),
             "Effect of "+feature,"shap_distribution","Hours")


def signals():
    if "desk_result" in st.session_state:
        current_signals()
        with st.expander("Historical market signals"):
            historical_signals()
    else:
        st.info("Run a forecast in Price Forecasting to see its watchlist. The example below is historical.")
        historical_signals()


def historical_signals():
    st.subheader("Market Signal Engine")
    st.caption("Analytical indicators only. No guaranteed returns, trading recommendations or individual confidence scores. "
               "Unexpected spikes and evening peaks can produce large errors.")
    day,n = choose("signal")
    has_shap = bool(day.attrs.get("has_shap", False))
    shap_frame = annual()[1] if has_shap else None
    result = MarketSignalEngine.indicators(day, n, shap_frame=shap_frame)
    hour = st.selectbox("Signal hour IST",range(24),format_func=lambda h:f"{h:02}:00")
    current = result.iloc[hour]
    a,b,c = st.columns(3)
    a.metric("Forecast · ₹/MWh",f"{current.Forecast:,.2f}")
    b.metric("Latest same hour · ₹/MWh",f"{current['Latest same hour']:,.2f}")
    pct = current["Change %"]
    c.metric(f"{current.Direction} · {current.Confidence}",f"{current.Change:+,.2f}",f"{pct:+.2f}%" if pd.notna(pct) else None)
    st.caption("Reference uses yesterday through 10:00 IST and two days earlier for later hours. "
               "Magnitude is the absolute difference. Percent is undefined for a zero reference.")
    for label,values in [("Highest",result.nlargest(3,"Forecast")),("Lowest",result.nsmallest(3,"Forecast"))]:
        st.write(f"**{label} forecast hours IST** · "+", ".join(values["Hour IST"]))
    lines(result.set_index("Hour IST")[["Forecast","Latest same hour"]],"Expected price movement","movement")
    table(result[["Hour IST","Forecast","Latest same hour","Direction","Change","Magnitude","Change %","Confidence","Status","watchlist_flag","key_drivers"]])
    if has_shap and day.iloc[hour][T] in annual()[1].index:
        _,v = drivers(day.iloc[hour])
        st.write(f"**Leading SHAP contributions at {hour:02}:00 IST · ₹/MWh**")
        table(v.head(3).rename("Contribution").rename_axis("Feature").reset_index())
    else:
        st.caption("Hourly SHAP attributions are displayed for the historical LightGBM replay.")


def show_score(day, run_id):
    stats = verification.score(day)
    st.write(desk_agent.verdict(day))
    a,b,c = st.columns(3)
    a.metric("Model MAE · ₹/MWh", f"{stats['MAE']:,.2f}")
    b.metric("Reference MAE · ₹/MWh", f"{stats['Reference MAE']:,.2f}")
    gain = stats["Gain %"]
    c.metric("Error reduction", f"{gain:+.2f}%" if np.isfinite(gain) else "Undefined")
    curve = day.set_index(day[T].dt.strftime("%H:%M").rename("Hour IST"))
    lines(curve[["actual_rs_mwh","forecast_rs_mwh","reference_rs_mwh"]].rename(columns={
        "actual_rs_mwh":"IEX price","forecast_rs_mwh":"Forecast","reference_rs_mwh":"Reference"}),
        "Published prices and original forecast", "verification_plot")
    st.caption("Lower MAE and RMSE are better. Positive error reduction means the model beat the reference. "
               "Direction excludes flat actual moves. MAPE excludes prices below ₹1/MWh.")
    table(pd.DataFrame([stats]))
    details = day[[T,"actual_rs_mwh","forecast_rs_mwh","reference_rs_mwh","model_error","reference_error"]]
    with st.expander("Hourly errors"):
        table(details)
    st.download_button("Download hourly results", details.to_csv(index=False).encode("utf-8-sig"),
                       f"verification_{run_id}.csv","text/csv", on_click="ignore")


def run_review(run_id, auto):
    day = verification.load(run_id)
    key = str(run_id)
    if verification.ACTUAL not in day:
        st.caption("Verification requires 96 quarter-hour prices. Only the selected date "
                   "and report settings go to IEX.")
        now = pd.Timestamp.now(tz=TZ)
        timer = "next_check_" + key
        due = auto and (timer not in st.session_state or now >= st.session_state[timer])
        if st.button("Verify against IEX now", key="verify_"+key, type="primary") or due:
            st.session_state[timer] = now + pd.Timedelta(minutes=15)
            try:
                with st.spinner("Checking published prices…"):
                    day = verification.verify(run_id)
            except (ValueError, OSError, KeyError) as exc:
                st.warning(f"Verification pending. {exc} The forecast is unchanged.")
    ask_agent(day, key)
    if verification.ACTUAL in day:
        runs = verification.history()
        selected = runs.loc[runs.id==run_id].iloc[0]
        checked = pd.Timestamp(selected.checked)
        st.caption(f"Prices retrieved {checked:%d %b %Y %H:%M} IST · Four 15-minute prices averaged per hour")
        show_score(day, run_id)
        with st.expander("Monthly performance"):
            st.caption("Earliest saved run per delivery date for this scenario, input source and model version. "
                       "Includes retrospective runs. A later rerun cannot replace a pending first attempt.")
            table(verification.monthly(runs, selected))


@st.fragment(run_every="15m")
def monitor_review(run_id):
    run_review(run_id, True)


def agent_page():
    st.subheader("Desk Agent")
    state = st.session_state
    if "desk_result" in state and "run_id" not in state:
        st.write("**Current unsaved forecast**")
        ask_agent(state.desk_result[0], "unsaved")
    runs = verification.history()
    if runs.empty:
        st.info("Generate a forecast with Fetch from IEX or Upload CSV or XLSX to start a saved history. "
                "Offline demos stay separate.")
        if "desk_result" not in state:
            st.write("**Simulated example · No market data**")
            ask_agent(example_day(), "example")
        return
    labels = {r.id: f"#{r.id} · {r.delivery} · {r.scenario.title()} · {r.source} · "
              f"{pd.Timestamp(r.created):%d %b %Y %H:%M:%S} IST" for r in runs.itertuples()}
    current = state.get("run_id")
    if current in labels and state.get("last_opened_run") != current:
        state["review_choice"] = current
        state["last_opened_run"] = current
    run_id = st.selectbox("Saved forecast · delivery date, scenario, source and generation time",
                          list(labels), format_func=labels.get, key="review_choice")
    st.caption("Retrospective comparison. Generation time alone cannot prove that prices were unpublished. "
               "Use forecasts recorded before release for a prospective evaluation.")
    auto = st.checkbox("Check this run automatically every 15 minutes while the dashboard is open",
                       key=f"auto_verify_{run_id}")
    if auto:
        monitor_review(run_id)
    else:
        run_review(run_id, False)


pages = {"Market Overview":overview,"Price Forecasting":forecast,"Model Comparison":comparison,
         "Explainable AI":explain,"Market Signals":signals,"Desk Agent":agent_page}
for tab,render in zip(st.tabs(list(pages), default="Price Forecasting"),pages.values()):
    with tab:
        try:
            render()
        except FileNotFoundError as exc:
            st.warning(f"Missing artifact • {Path(exc.filename).name}. Restore the saved data bundle.")
        except (OSError, ValueError, KeyError, TypeError, IndexError, sqlite3.Error) as exc:
            st.error(f"Cannot display this section. Check the selection and artifact schema. {exc}")
