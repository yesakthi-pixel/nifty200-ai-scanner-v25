
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests

from io import StringIO
from concurrent.futures import ThreadPoolExecutor, as_completed
from zoneinfo import ZoneInfo
from datetime import datetime, time as dt_time

from scanner_engine import scan_reversal


# ==========================================
# NIFTY 200 SCANNER V3.0
# DATA FRESHNESS MONITOR
# ==========================================

IST = ZoneInfo("Asia/Kolkata")

NIFTY200_URL = (
    "https://www.niftyindices.com/IndexConstituent/"
    "ind_nifty200list.csv"
)

REQUIRED = ["Open", "High", "Low", "Close", "Volume"]

FRESH_MINUTES = 7
DELAYED_MINUTES = 15

st.set_page_config(
    page_title="NIFTY 200 Scanner V3.0",
    page_icon="📈",
    layout="wide"
)

st.title("📈 NIFTY 200 EMA + VWAP SCANNER V3.0")

st.caption(
    "5M | EMA 9/21 | VWAP | RSI 14 | "
    "RELATIVE VOLUME 1.5X | DATA MONITOR"
)


# ==========================================
# TIME FUNCTIONS
# ==========================================

def current_ist():

    return datetime.now(IST)


def market_is_open(now):

    if now.weekday() >= 5:
        return False

    current_time = now.time()

    return (
        dt_time(9, 15) <= current_time < dt_time(15, 30)
    )


def format_time(value):

    if value is None:
        return "N/A"

    return value.strftime("%d-%m-%Y %H:%M:%S")


def classify_data_age(age_minutes, market_open):

    if not market_open:
        return "MARKET CLOSED"

    if age_minutes <= FRESH_MINUTES:
        return "FRESH"

    if age_minutes <= DELAYED_MINUTES:
        return "DELAYED"

    return "STALE"


# ==========================================
# NIFTY 200 STOCK LOADER
# ==========================================

@st.cache_data(ttl=86400, show_spinner=False)
def load_nifty200_symbols():

    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "text/csv,*/*"
    }

    response = requests.get(
        NIFTY200_URL,
        headers=headers,
        timeout=25
    )

    response.raise_for_status()

    df = pd.read_csv(StringIO(response.text))

    if "Symbol" not in df.columns:
        raise ValueError("Symbol column missing")

    return sorted(
        df["Symbol"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )


# ==========================================
# YAHOO FINANCE DATA NORMALIZATION
# ==========================================

def normalize_yfinance_data(raw):

    if raw is None or raw.empty:
        return pd.DataFrame()

    data = raw.copy()

    if isinstance(data.columns, pd.MultiIndex):

        matched = False

        for level in range(data.columns.nlevels):

            values = set(
                data.columns.get_level_values(level)
            )

            if set(REQUIRED).issubset(values):

                data.columns = (
                    data.columns.get_level_values(level)
                )

                matched = True
                break

        if not matched:
            return pd.DataFrame()

    data = data.loc[
        :, ~data.columns.duplicated()
    ]

    if not set(REQUIRED).issubset(data.columns):
        return pd.DataFrame()

    data = data[REQUIRED].copy()

    for col in REQUIRED:

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    data = data.dropna(subset=REQUIRED)

    data = data[
        (data["Close"] > 0) &
        (data["High"] >= data["Low"]) &
        (data["Volume"] >= 0)
    ]

    if not isinstance(data.index, pd.DatetimeIndex):
        return pd.DataFrame()

    if data.index.tz is None:

        data.index = data.index.tz_localize(IST)

    else:

        data.index = data.index.tz_convert(IST)

    return data.sort_index()


# ==========================================
# COMPLETED 5 MIN CANDLES
# Yahoo timestamps represent candle start
# ==========================================

def get_completed_candles(data):

    if data.empty:
        return data

    now = pd.Timestamp.now(tz=IST)

    candle_end = (
        data.index + pd.Timedelta(minutes=5)
    )

    completed_mask = candle_end <= now

    return data.loc[completed_mask].copy()


# ==========================================
# SINGLE STOCK SCANNER
# ==========================================

def scan_stock(symbol):

    fetched_at = current_ist()

    try:

        raw = yf.download(
            symbol + ".NS",
            period="5d",
            interval="5m",
            auto_adjust=False,
            progress=False,
            threads=False,
            prepost=False,
            timeout=20
        )

        fetched_at = current_ist()

        if raw is None or raw.empty:

            return {
                "Stock": symbol,
                "Signal": "NO DATA",
                "Data Status": "INVALID",
                "Last Candle Time": "N/A",
                "Data Fetched At": format_time(fetched_at),
                "Data Age (Min)": None,
                "Reason": "Yahoo Finance returned no data"
            }

        data = normalize_yfinance_data(raw)

        if data.empty:

            return {
                "Stock": symbol,
                "Signal": "INVALID DATA",
                "Data Status": "INVALID",
                "Last Candle Time": "N/A",
                "Data Fetched At": format_time(fetched_at),
                "Data Age (Min)": None,
                "Reason": "Data normalization failed"
            }

        data = get_completed_candles(data)

        if len(data) < 30:

            return {
                "Stock": symbol,
                "Signal": "INSUFFICIENT DATA",
                "Data Status": "INVALID",
                "Last Candle Time": "N/A",
                "Data Fetched At": format_time(fetched_at),
                "Data Age (Min)": None,
                "Reason": "Need at least 30 completed candles"
            }

        # Last completed candle END time
        last_candle_end = (
            data.index[-1] +
            pd.Timedelta(minutes=5)
        )

        now = pd.Timestamp.now(tz=IST)

        age_minutes = max(
            0,
            (now - last_candle_end).total_seconds() / 60
        )

        is_open = market_is_open(now.to_pydatetime())

        data_status = classify_data_age(
            age_minutes,
            is_open
        )

        # ==================================
        # V3.0 ENGINE
        # ==================================

        result = scan_reversal(data)

        if result is None:

            return {
                "Stock": symbol,
                "Signal": "WAIT",
                "Data Status": "INVALID",
                "Last Candle Time": format_time(
                    last_candle_end.to_pydatetime()
                ),
                "Data Fetched At": format_time(fetched_at),
                "Data Age (Min)": round(age_minutes, 1),
                "Reason": "Indicator data unavailable"
            }

        raw_signal = result["Signal"]

        # ==================================
        # DATA SAFETY FILTER
        # ==================================

        if data_status == "STALE":

            signal = "STALE DATA"

        elif data_status == "MARKET CLOSED":

            signal = "MARKET CLOSED"

        else:

            signal = raw_signal

        return {

            "Stock": symbol,

            "Signal": signal,

            "Original Signal": raw_signal,

            "Price": result["Price"],

            "EMA9": result["EMA9"],

            "EMA21": result["EMA21"],

            "EMA Cross": result["EMA_Cross"],

            "VWAP": result["VWAP"],

            "VWAP Status": result["VWAP_Status"],

            "RSI": result["RSI"],

            "Relative Volume": result["Rel_Volume"],

            "Volume Confirm": result["Volume_Confirm"],

            "BUY Score": result["Bullish_Score"],

            "SELL Score": result["Bearish_Score"],

            "Last Candle Time": format_time(
                last_candle_end.to_pydatetime()
            ),

            "Data Fetched At": format_time(fetched_at),

            "Data Age (Min)": round(age_minutes, 1),

            "Data Status": data_status,

            "Reason": (
                "Data is older than 15 minutes"
                if data_status == "STALE"
                else ""
            )
        }

    except Exception as exc:

        return {
            "Stock": symbol,
            "Signal": "ERROR",
            "Data Status": "INVALID",
            "Last Candle Time": "N/A",
            "Data Fetched At": format_time(fetched_at),
            "Data Age (Min)": None,
            "Reason": str(exc)[:200]
        }


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("⚙️ Scanner Settings")

st.sidebar.write("Version: V3.0")
st.sidebar.write("Universe: NIFTY 200")
st.sidebar.write("Timeframe: 5 Minutes")
st.sidebar.write("EMA: 9 / 21")
st.sidebar.write("VWAP: Session VWAP")
st.sidebar.write("RSI: 14")
st.sidebar.write("BUY RSI: Above 50")
st.sidebar.write("SELL RSI: Below 50")
st.sidebar.write("Volume: 1.5X")

st.sidebar.divider()

st.sidebar.subheader("Data Monitoring")

st.sidebar.write("Fresh: 0–7 min")
st.sidebar.write("Delayed: 7–15 min")
st.sidebar.write("Stale: Above 15 min")


# ==========================================
# MAIN DASHBOARD
# ==========================================

try:

    symbols = load_nifty200_symbols()

except Exception as exc:

    symbols = []

    st.error(f"Stock Loader Error: {exc}")


if symbols:

    st.success(
        f"NIFTY 200 Stocks Loaded: {len(symbols)}"
    )

    st.divider()

    # ======================================
    # GLOBAL DATA STATUS
    # ======================================

    now = current_ist()

    market_open = market_is_open(now)

    a, b, c = st.columns(3)

    a.metric(
        "Current IST Time",
        now.strftime("%H:%M:%S")
    )

    b.metric(
        "Market Status",
        "OPEN" if market_open else "CLOSED"
    )

    c.metric(
        "Timeframe",
        "5 MIN"
    )

    st.divider()

    workers = st.slider(
        "Parallel Workers",
        1,
        8,
        3
    )

    # ======================================
    # START SCANNER
    # ======================================

    if st.button(
        "🚀 START V3.0 SCANNER",
        type="primary",
        use_container_width=True
    ):

        results = []

        progress = st.progress(0)

        status = st.empty()

        with ThreadPoolExecutor(
            max_workers=workers
        ) as executor:

            futures = {
                executor.submit(scan_stock, symbol): symbol
                for symbol in symbols
            }

            total = len(futures)

            for completed, future in enumerate(
                as_completed(futures),
                start=1
            ):

                try:

                    result = future.result()

                    if result is not None:
                        results.append(result)

                except Exception as exc:

                    symbol = futures[future]

                    results.append({
                        "Stock": symbol,
                        "Signal": "ERROR",
                        "Data Status": "INVALID",
                        "Reason": str(exc)[:200]
                    })

                progress.progress(completed / total)

                status.text(
                    f"Scanning {completed}/{total} stocks"
                )

        results_df = pd.DataFrame(results)

        st.session_state["v30_results"] = results_df

        progress.empty()
        status.empty()

        st.success("V3.0 Scanner Completed!")


    # ======================================
    # DISPLAY RESULTS
    # ======================================

    if "v30_results" in st.session_state:

        df = st.session_state["v30_results"].copy()

        st.divider()

        st.subheader("📊 SCANNER RESULTS")

        # SIGNAL COUNTS

        buy_count = int(
            (df["Signal"] == "BUY").sum()
        )

        sell_count = int(
            (df["Signal"] == "SELL").sum()
        )

        wait_count = int(
            (df["Signal"] == "WAIT").sum()
        )

        fresh_count = int(
            (df["Data Status"] == "FRESH").sum()
        )

        delayed_count = int(
            (df["Data Status"] == "DELAYED").sum()
        )

        stale_count = int(
            (df["Data Status"] == "STALE").sum()
        )

        error_count = int(
            (df["Data Status"] == "INVALID").sum()
        )

        # SIGNAL METRICS

        a, b, c = st.columns(3)

        a.metric("🟢 BUY", buy_count)
        b.metric("🔴 SELL", sell_count)
        c.metric("⏳ WAIT", wait_count)

        # DATA METRICS

        d, e, f, g = st.columns(4)

        d.metric("🟢 FRESH", fresh_count)
        e.metric("🟡 DELAYED", delayed_count)
        f.metric("🔴 STALE", stale_count)
        g.metric("⚠️ INVALID", error_count)

        st.divider()

        # ==================================
        # DATA FRESHNESS REPORT
        # ==================================

        st.subheader("🕒 DATA FRESHNESS MONITOR")

        st.caption(
            "Last Candle Time = End time of latest completed "
            "5-minute candle. Data Fetched At = App retrieval time."
        )

        monitor_columns = [
            "Stock",
            "Last Candle Time",
            "Data Fetched At",
            "Data Age (Min)",
            "Data Status"
        ]

        monitor_df = df[
            [
                col for col in monitor_columns
                if col in df.columns
            ]
        ]

        st.dataframe(
            monitor_df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # ==================================
        # SIGNAL FILTER
        # ==================================

        st.subheader("🔎 SIGNAL FILTER")

        choice = st.selectbox(
            "Select Results",
            [
                "ALL",
                "BUY",
                "SELL",
                "WAIT",
                "FRESH",
                "DELAYED",
                "STALE",
                "MARKET CLOSED",
                "ERRORS"
            ]
        )

        if choice in ["BUY", "SELL", "WAIT"]:

            view = df[
                df["Signal"] == choice
            ]

        elif choice in [
            "FRESH", "DELAYED", "STALE",
            "MARKET CLOSED"
        ]:

            view = df[
                df["Data Status"] == choice
            ]

        elif choice == "ERRORS":

            view = df[
                df["Data Status"] == "INVALID"
            ]

        else:

            view = df

        st.dataframe(
            view,
            use_container_width=True,
            hide_index=True
        )

        # ==================================
        # CSV DOWNLOAD
        # ==================================

        st.divider()

        csv_data = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "📥 DOWNLOAD V3.0 CSV",
            data=csv_data,
            file_name="nifty200_v30_results.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.caption(
            "Source: Yahoo Finance Free Data. "
            "Fetch timestamp is not the provider publication timestamp. "
            "Real-time delivery is not guaranteed."
        )

else:

    st.warning(
        "NIFTY 200 stock list unavailable. "
        "Check internet connection."
    )


st.divider()

st.caption(
    "NIFTY 200 SCANNER V3.0 | "
    "EMA 9/21 + VWAP + RSI 14 + Volume 1.5X + Data Monitor"
)
