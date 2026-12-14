import streamlit as st
import pandas as pd
import requests

from io import StringIO
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from zoneinfo import ZoneInfo

from scanner_engine import scan_stock

from nse_data import (
    load_nse_bhavcopy,
    compare_nse_yahoo
)


# ==========================================
# APP CONFIG
# ==========================================

IST = ZoneInfo("Asia/Kolkata")

NIFTY200_URL = (
    "https://www.niftyindices.com/IndexConstituent/"
    "ind_nifty200list.csv"
)

st.set_page_config(
    page_title="NSE TOP 200 AI SCANNER V3.2",
    page_icon="📈",
    layout="wide"
)


# ==========================================
# DASHBOARD HEADER
# ==========================================

st.title("📈 NSE TOP 200 AI SCANNER V3.2")

st.caption(
    "NIFTY 200 | 5 MIN | EMA 9/21 | VWAP | RSI | "
    "RELATIVE VOLUME | NSE DATA VALIDATION"
)

st.info(
    "Yahoo Finance provides 5-minute market data. "
    "NSE Bhavcopy provides daily reference data. "
    "Yahoo data is not guaranteed real-time."
)


# ==========================================
# LOAD NIFTY 200 STOCKS
# ==========================================

@st.cache_data(ttl=86400, show_spinner=False)
def load_symbols():

    headers = {
        "User-Agent": "Mozilla/5.0"
    }

    response = requests.get(
        NIFTY200_URL,
        headers=headers,
        timeout=20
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
            "NIFTY 200 Symbol column not found"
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
# CURRENT IST TIME
# ==========================================

current_time = datetime.now(IST)

st.write(
    "🕒 Current IST Time:",
    current_time.strftime("%d-%m-%Y %H:%M:%S")
)


# ==========================================
# SCAN CONTROLS
# ==========================================

st.divider()

st.subheader("🔍 NIFTY 200 SCANNER")

c1, c2 = st.columns(2)

with c1:

    run_scan = st.button(
        "🔄 START NIFTY 200 SCAN",
        type="primary",
        use_container_width=True
    )

with c2:

    clear_results = st.button(
        "🗑️ CLEAR RESULTS",
        use_container_width=True
    )


if clear_results:

    st.session_state.pop(
        "v32_results",
        None
    )

    st.session_state.pop(
        "v31_results",
        None
    )

    st.rerun()


# ==========================================
# RUN SCANNER
# ==========================================

if run_scan:

    try:

        with st.spinner(
            "Loading NIFTY 200 stocks..."
        ):

            symbols = load_symbols()

        results = []

        total = len(symbols)

        progress = st.progress(0)

        status_text = st.empty()

        # ==================================
        # MULTITHREAD SCANNING
        # ==================================

        with ThreadPoolExecutor(
            max_workers=5
        ) as executor:

            futures = {
                executor.submit(
                    scan_stock,
                    symbol
                ): symbol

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

                        raise ValueError(
                            "Invalid scanner result"
                        )

                except Exception as error:

                    result = {

                        "Stock": symbol,

                        "Signal": "WAIT",

                        "Original Signal": "WAIT",

                        "Data Status": "STALE",

                        "Reason": str(error)[:180]

                    }

                results.append(result)

                progress.progress(
                    i / total
                )

                status_text.write(
                    f"Scanning {i}/{total}: {symbol}"
                )

        # ==================================
        # RESULT DATAFRAME
        # ==================================

        result_df = pd.DataFrame(results)

        required_defaults = {

            "Stock": "",

            "Signal": "WAIT",

            "Original Signal": "WAIT",

            "Data Status": "STALE",

            "BUY Score": 0,

            "SELL Score": 0,

            "Reason": ""

        }

        for col, default in required_defaults.items():

            if col not in result_df.columns:

                result_df[col] = default

        result_df["BUY Score"] = pd.to_numeric(
            result_df["BUY Score"],
            errors="coerce"
        ).fillna(0)

        result_df["SELL Score"] = pd.to_numeric(
            result_df["SELL Score"],
            errors="coerce"
        ).fillna(0)

        # ==================================
        # SORT RESULTS
        # ==================================

        signal_order = {
            "BUY": 0,
            "SELL": 1,
            "WAIT": 2
        }

        result_df["_sort"] = (
            result_df["Signal"]
            .map(signal_order)
            .fillna(3)
        )

        result_df = (
            result_df
            .sort_values(
                ["_sort", "BUY Score", "SELL Score"],
                ascending=[True, False, False]
            )
            .drop(columns=["_sort"])
            .reset_index(drop=True)
        )

        st.session_state["v32_results"] = result_df

        # Retain compatibility with earlier session code
        st.session_state["v31_results"] = result_df

        progress.progress(1.0)

        status_text.success(
            f"Scan completed! {len(result_df)} stocks processed."
        )

    except Exception as error:

        st.error(
            f"Scanner Error: {error}"
        )


# ==========================================
# DISPLAY SCANNER RESULTS
# ==========================================

if "v32_results" in st.session_state:

    df = st.session_state[
        "v32_results"
    ].copy()

    # ======================================
    # SUMMARY COUNTS
    # ======================================

    total = len(df)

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

    buy_count = int(
        (df["Signal"] == "BUY").sum()
    )

    sell_count = int(
        (df["Signal"] == "SELL").sum()
    )

    wait_count = int(
        (df["Signal"] == "WAIT").sum()
    )

    # ======================================
    # SUMMARY DASHBOARD
    # ======================================

    st.divider()

    st.subheader("📊 SCANNER SUMMARY")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "TOTAL STOCKS",
        total
    )

    c2.metric(
        "FRESH DATA",
        fresh
    )

    c3.metric(
        "DELAYED DATA",
        delayed
    )

    c4, c5, c6 = st.columns(3)

    c4.metric(
        "STALE DATA",
        stale
    )

    c5.metric(
        "BUY SIGNALS",
        buy_count
    )

    c6.metric(
        "SELL SIGNALS",
        sell_count
    )

    st.caption(
        f"WAIT: {wait_count} | "
        f"MARKET CLOSED: {closed}"
    )

    # ======================================
    # SIGNAL DISTRIBUTION
    # ======================================

    st.divider()

    st.subheader("🎯 SIGNAL DISTRIBUTION")

    signal_data = pd.DataFrame({

        "Signal": [
            "BUY",
            "SELL",
            "WAIT"
        ],

        "Count": [
            buy_count,
            sell_count,
            wait_count
        ]

    })

    st.bar_chart(
        signal_data.set_index("Signal")
    )

    # ======================================
    # STOCK FILTER
    # ======================================

    st.divider()

    st.subheader("🔍 STOCK FILTER")

    f1, f2 = st.columns(2)

    with f1:

        selected_status = st.selectbox(
            "Data Status",

            [
                "ALL",
                "FRESH",
                "DELAYED",
                "STALE",
                "MARKET CLOSED"
            ]
        )

    with f2:

        selected_signals = st.multiselect(
            "Trading Signal",

            [
                "BUY",
                "SELL",
                "WAIT"
            ],

            default=[
                "BUY",
                "SELL",
                "WAIT"
            ]
        )

    view = df.copy()

    if selected_status != "ALL":

        view = view[
            view["Data Status"] == selected_status
        ]

    view = view[
        view["Signal"].isin(selected_signals)
    ]

    # ======================================
    # RESULT TABLE
    # ======================================

    st.subheader("📋 STOCK SCAN RESULTS")

    preferred_columns = [

        "Stock",

        "Signal",

        "Original Signal",

        "Price",

        "EMA9",

        "EMA21",

        "EMA Cross",

        "VWAP",

        "VWAP Status",

        "RSI",

        "Relative Volume",

        "Volume Confirm",

        "BUY Score",

        "SELL Score",

        "Last Candle Time",

        "Data Fetched At",

        "Data Age (Min)",

        "Data Status",

        "Reason"

    ]

    available_columns = [
        col for col in preferred_columns
        if col in view.columns
    ]

    st.dataframe(
        view[available_columns],
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Showing {len(view)} stocks"
    )

    # ======================================
    # FRESH BUY STOCKS
    # ======================================

    st.divider()

    st.subheader("🟢 FRESH BUY STOCKS")

    buy_stocks = df[
        df["Signal"] == "BUY"
    ].copy()

    if not buy_stocks.empty:

        buy_columns = [
            col for col in preferred_columns
            if col in buy_stocks.columns
        ]

        st.dataframe(
            buy_stocks[buy_columns],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No Fresh BUY signals available."
        )

    # ======================================
    # FRESH SELL STOCKS
    # ======================================

    st.subheader("🔴 FRESH SELL STOCKS")

    sell_stocks = df[
        df["Signal"] == "SELL"
    ].copy()

    if not sell_stocks.empty:

        st.dataframe(
            sell_stocks,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No Fresh SELL signals available."
        )

    # ======================================
    # DOWNLOAD SCANNER CSV
    # ======================================

    st.divider()

    csv_data = df.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(

        label="⬇️ DOWNLOAD V3.2 SCANNER CSV",

        data=csv_data,

        file_name="nifty200_v32_results.csv",

        mime="text/csv",

        use_container_width=True

    )


# ==========================================
# DATA FRESHNESS RULES
# ==========================================

st.divider()

st.subheader("🛡️ DATA FRESHNESS ENGINE")

st.markdown("""
| Data Status | Condition | Final Signal |
|---|---|---|
| FRESH | 0–10 minutes | BUY / SELL allowed |
| DELAYED | 10–30 minutes | WAIT |
| STALE | Above 30 minutes | WAIT |
| MARKET CLOSED | Market closed | WAIT |

- All stocks remain visible.
- Original Signal is retained.
- Only FRESH data can produce an actionable signal.
""")


# ==========================================
# NSE BHAVCOPY INTEGRATION
# ==========================================

st.divider()

st.title("🇮🇳 NSE DATA INTEGRATION")

st.caption(
    "NSE Official Bhavcopy CSV + Yahoo Finance Comparison"
)

uploaded_file = st.file_uploader(

    "📂 Upload NSE Bhavcopy CSV",

    type=["csv"],

    key="nse_bhavcopy"

)


if uploaded_file is not None:

    try:

        # ==================================
        # LOAD NSE DATA
        # ==================================

        nse_df = load_nse_bhavcopy(
            uploaded_file
        )

        st.success(
            f"NSE Data Loaded Successfully: {len(nse_df)} rows"
        )

        st.subheader("📄 NSE BHAVCOPY DATA")

        st.dataframe(
            nse_df,
            use_container_width=True,
            hide_index=True
        )

        # ==================================
        # YAHOO VS NSE
        # ==================================

        if "v32_results" in st.session_state:

            yahoo_df = st.session_state[
                "v32_results"
            ].copy()

            comparison = compare_nse_yahoo(
                yahoo_df,
                nse_df
            )

            if comparison is not None:

                st.divider()

                st.subheader(
                    "📊 YAHOO vs NSE COMPARISON"
                )

                matched = int(
                    comparison["NSE Match"].sum()
                )

                unmatched = (
                    len(comparison) - matched
                )

                c1, c2 = st.columns(2)

                c1.metric(
                    "NSE MATCHED",
                    matched
                )

                c2.metric(
                    "NOT MATCHED",
                    unmatched
                )

                st.dataframe(
                    comparison,
                    use_container_width=True,
                    hide_index=True
                )

                # ==================================
                # DOWNLOAD COMPARISON CSV
                # ==================================

                comparison_csv = comparison.to_csv(
                    index=False
                ).encode("utf-8-sig")

                st.download_button(

                    label="⬇️ DOWNLOAD NSE COMPARISON CSV",

                    data=comparison_csv,

                    file_name="nse_yahoo_comparison.csv",

                    mime="text/csv",

                    use_container_width=True

                )

        else:

            st.warning(
                "முதலில் NIFTY 200 Scanner இயக்கவும்."
            )

    except Exception as error:

        st.error(
            f"NSE Integration Error: {error}"
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "NIFTY 200 AI SCANNER V3.2 | "
    "Yahoo Finance + NSE Bhavcopy | "
    "Free Data Edition"
)

st.caption(
    "NSE daily Bhavcopy is reference data, "
    "not a real-time 5-minute market feed."
)

st.caption(
    "Scanner signals are technical screening outputs, "
    "not guaranteed trading recommendations."
    )
