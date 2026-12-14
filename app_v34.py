
import streamlit as st
import pandas as pd
import requests

from io import StringIO
from datetime import datetime
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed

from scanner_engine_v34 import scan_stock


# ==========================================
# V3.4 CONFIG
# ==========================================

IST = ZoneInfo("Asia/Kolkata")

NIFTY200_URL = (
    "https://www.niftyindices.com/IndexConstituent/"
    "ind_nifty200list.csv"
)

st.set_page_config(
    page_title="NIFTY 200 AI SCANNER V3.4",
    page_icon="📈",
    layout="wide"
)

st.title("📈 NIFTY 200 AI SCANNER V3.4")

st.caption(
    "5M COMPLETED CANDLES | EMA 9/21 | RSI | VWAP | "
    "RELATIVE VOLUME | DATA FRESHNESS ENGINE"
)

st.info(
    "Yahoo Finance intraday data is not guaranteed "
    "to be real-time. Only fresh data can pass "
    "the final signal gate."
)


# ==========================================
# NIFTY 200 LOADER
# ==========================================

@st.cache_data(ttl=86400, show_spinner=False)
def load_symbols():

    response = requests.get(
        NIFTY200_URL,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=25
    )

    response.raise_for_status()

    data = pd.read_csv(
        StringIO(response.text)
    )

    symbol_col = next(
        (
            col for col in data.columns
            if "symbol" in col.lower()
        ),
        None
    )

    if symbol_col is None:
        raise ValueError(
            "NIFTY 200 Symbol column missing"
        )

    return (
        data[symbol_col]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )


# ==========================================
# HEADER
# ==========================================

st.divider()

st.write(
    "🕒 Current IST:",
    datetime.now(IST).strftime(
        "%d-%m-%Y %H:%M:%S"
    )
)


# ==========================================
# SCANNER CONTROL
# ==========================================

st.header("🔍 NIFTY 200 SCANNER")

if st.button(
    "🚀 START V3.4 SCAN",
    type="primary",
    use_container_width=True
):

    try:

        symbols = load_symbols()

        results = []

        progress = st.progress(0)
        status = st.empty()

        with ThreadPoolExecutor(
            max_workers=5
        ) as executor:

            futures = {
                executor.submit(scan_stock, symbol): symbol
                for symbol in symbols
            }

            for i, future in enumerate(
                as_completed(futures),
                start=1
            ):

                symbol = futures[future]

                try:

                    result = future.result()

                    if not isinstance(result, dict):
                        result = {
                            "Stock": symbol,
                            "Signal": "WAIT",
                            "Original Signal": "WAIT",
                            "Data Status": "STALE",
                            "Reason": "Invalid scanner result"
                        }

                    result.setdefault(
                        "Stock",
                        symbol
                    )

                except Exception as error:

                    result = {
                        "Stock": symbol,
                        "Signal": "WAIT",
                        "Original Signal": "WAIT",
                        "Data Status": "STALE",
                        "Reason": str(error)[:150]
                    }

                results.append(result)

                progress.progress(
                    i / len(symbols)
                )

                status.write(
                    f"Scanning {i}/{len(symbols)}: {symbol}"
                )

        df = pd.DataFrame(results)

        defaults = {
            "Signal": "WAIT",
            "Original Signal": "WAIT",
            "Data Status": "STALE",
            "Data Age (Min)": None,
            "Last Candle Time": None,
            "Candle Close Time": None,
            "Data Fetched At": None,
            "BUY Score": 0,
            "SELL Score": 0,
            "Reason": ""
        }

        for col, default in defaults.items():

            if col not in df.columns:
                df[col] = default

        st.session_state["v34_results"] = df

        st.session_state["v34_scan_time"] = (
            datetime.now(IST).strftime(
                "%d-%m-%Y %H:%M:%S"
            )
        )

        status.success(
            f"Scan completed: {len(df)} stocks"
        )

    except Exception as error:

        st.error(
            f"Scanner Error: {error}"
        )


# ==========================================
# RESULTS DASHBOARD
# ==========================================

if "v34_results" in st.session_state:

    df = st.session_state[
        "v34_results"
    ].copy()

    st.divider()

    st.header("📊 V3.4 SCANNER SUMMARY")

    total = len(df)

    buy = int(
        (df["Signal"] == "BUY").sum()
    )

    sell = int(
        (df["Signal"] == "SELL").sum()
    )

    wait = int(
        (df["Signal"] == "WAIT").sum()
    )

    fresh = int(
        (df["Data Status"] == "FRESH").sum()
    )

    delayed = int(
        (df["Data Status"] == "DELAYED").sum()
    )

    stale = int(
        (df["Data Status"] == "STALE").sum()
    )

    closed = int(
        (df["Data Status"] == "MARKET CLOSED").sum()
    )

    a, b, c = st.columns(3)

    a.metric("TOTAL STOCKS", total)
    b.metric("BUY", buy)
    c.metric("SELL", sell)

    d, e, f = st.columns(3)

    d.metric("FRESH", fresh)
    e.metric("DELAYED", delayed)
    f.metric("STALE", stale)

    st.metric("MARKET CLOSED", closed)

    st.caption(
        "Last Scan: "
        + st.session_state.get(
            "v34_scan_time",
            "Unavailable"
        )
    )


    # ======================================
    # DATA FRESHNESS MONITOR
    # ======================================

    st.divider()

    st.header("🕒 DATA FRESHNESS MONITOR")

    freshness_columns = [
        "Stock",
        "Last Candle Time",
        "Candle Close Time",
        "Data Fetched At",
        "Data Age (Min)",
        "Data Status"
    ]

    available = [
        col for col in freshness_columns
        if col in df.columns
    ]

    st.dataframe(
        df[available],
        use_container_width=True,
        hide_index=True
    )


    # ======================================
    # ACTIONABLE STOCK FILTER
    # ======================================

    st.divider()

    st.header("🎯 ACTIONABLE STOCKS")

    selected_signal = st.selectbox(
        "Select Signal",
        [
            "BUY + SELL",
            "BUY",
            "SELL",
            "ALL",
            "WAIT"
        ],
        index=0
    )

    selected_freshness = st.selectbox(
        "Select Data Status",
        [
            "ALL",
            "FRESH",
            "DELAYED",
            "STALE",
            "MARKET CLOSED"
        ],
        index=0
    )

    filtered = df.copy()

    if selected_signal == "BUY + SELL":

        filtered = filtered[
            filtered["Signal"].isin(
                ["BUY", "SELL"]
            )
        ]

    elif selected_signal != "ALL":

        filtered = filtered[
            filtered["Signal"] == selected_signal
        ]

    if selected_freshness != "ALL":

        filtered = filtered[
            filtered["Data Status"] == selected_freshness
        ]

    st.divider()

    st.header("📋 ACTIONABLE STOCK RESULTS")

    st.caption(
        f"Showing {len(filtered)} stocks"
    )

    if filtered.empty:

        st.info(
            "No BUY / SELL signals available. "
            "WAIT stocks are hidden by default."
        )

    else:

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )


    # ======================================
    # FINAL BUY SIGNALS
    # ======================================

    st.divider()

    st.subheader("🟢 FINAL BUY SIGNALS")

    buy_df = df[
        df["Signal"] == "BUY"
    ].copy()

    if buy_df.empty:

        st.info("No final BUY signals.")

    else:

        st.dataframe(
            buy_df,
            use_container_width=True,
            hide_index=True
        )


    # ======================================
    # FINAL SELL SIGNALS
    # ======================================

    st.subheader("🔴 FINAL SELL SIGNALS")

    sell_df = df[
        df["Signal"] == "SELL"
    ].copy()

    if sell_df.empty:

        st.info("No final SELL signals.")

    else:

        st.dataframe(
            sell_df,
            use_container_width=True,
            hide_index=True
        )


    # ======================================
    # DOWNLOAD
    # ======================================

    st.divider()

    st.download_button(
        "⬇️ DOWNLOAD V3.4 SCANNER CSV",
        df.to_csv(
            index=False
        ).encode("utf-8-sig"),
        "nifty200_v34_results.csv",
        "text/csv",
        use_container_width=True
    )


# ==========================================
# DATA RULES
# ==========================================

st.divider()

st.header("ℹ️ V3.4 DATA RULES")

st.markdown(
    """
    - **FRESH:** Completed candle age is up to 10 minutes.
    - **DELAYED:** Completed candle age is above 10 and up to 30 minutes.
    - **STALE:** Data age exceeds 30 minutes or fetch validation fails.
    - **MARKET CLOSED:** Outside configured weekday market hours.
    - Only FRESH data can pass the final signal gate.
    - Yahoo Finance data is not guaranteed real-time.
    - NSE holidays are not yet included in the market calendar.
    """
)

st.caption(
    "NIFTY 200 AI SCANNER V3.4 | "
    "Technical screening only. "
    "Signals are not guaranteed trading recommendations."
        )
    
