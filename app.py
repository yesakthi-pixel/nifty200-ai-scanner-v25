import streamlit as st
import pandas as pd
import requests

from io import StringIO
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from zoneinfo import ZoneInfo

from scanner_engine import scan_stock


# ==========================================
# APP CONFIG
# ==========================================

IST = ZoneInfo("Asia/Kolkata")

NIFTY200_URL = (
    "https://www.niftyindices.com/IndexConstituent/"
    "ind_nifty200list.csv"
)

st.set_page_config(
    page_title="NSE TOP 200 AI SCANNER V3.1",
    page_icon="📈",
    layout="wide"
)


# ==========================================
# DASHBOARD HEADER
# ==========================================

st.title("📈 NSE TOP 200 AI SCANNER V3.1")

st.caption(
    "5 MIN | EMA 9/21 | VWAP | RSI | "
    "RELATIVE VOLUME | DATA FRESHNESS ENGINE"
)


# ==========================================
# LOAD NIFTY 200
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
        .unique()
        .tolist()
    )


# ==========================================
# DATA SOURCE INFORMATION
# ==========================================

st.info(
    "Data Source: Yahoo Finance Free Data | "
    "Not guaranteed real-time exchange feed. "
    "FRESH status is based on candle timestamp."
)


# ==========================================
# CURRENT TIME
# ==========================================

current_time = datetime.now(IST)

st.write(
    "🕒 Current IST Time:",
    current_time.strftime("%d-%m-%Y %H:%M:%S")
)


# ==========================================
# SCAN BUTTON
# ==========================================

if st.button(
    "🔄 START NIFTY 200 SCAN",
    type="primary",
    use_container_width=True
):

    try:

        symbols = load_symbols()

        results = []

        progress = st.progress(0)

        status_text = st.empty()

        total = len(symbols)

        # ==================================
        # MULTITHREAD SCANNING
        # ==================================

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

                try:

                    result = future.result()

                except Exception as error:

                    result = {
                        "Stock": futures[future],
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
                    f"Scanning {i}/{total}: "
                    f"{futures[future]}"
                )

        # ==================================
        # DATAFRAME
        # ==================================

        result_df = pd.DataFrame(results)

        # Ensure all required columns exist
        required_columns = [
            "Signal",
            "Original Signal",
            "Data Status",
            "BUY Score",
            "SELL Score"
        ]

        for col in required_columns:

            if col not in result_df.columns:

                if col == "Data Status":
                    result_df[col] = "STALE"

                elif col in ["BUY Score", "SELL Score"]:
                    result_df[col] = 0

                else:
                    result_df[col] = "WAIT"

        # ==================================
        # SORT RESULTS
        # ==================================

        result_df = result_df.sort_values(
            by=["Signal", "BUY Score"],
            ascending=[True, False]
        )

        st.session_state["v31_results"] = result_df

        status_text.success(
            f"Scan completed! {len(result_df)} stocks processed."
        )

    except Exception as error:

        st.error(
            f"Scanner Error: {error}"
        )


# ==========================================
# DISPLAY RESULTS
# ==========================================

if "v31_results" in st.session_state:

    df = st.session_state["v31_results"].copy()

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

    # ==================================
    # SUMMARY METRICS
    # ==================================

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

    # ==================================
    # SIGNAL DISTRIBUTION
    # ==================================

    st.divider()

    st.subheader("🎯 SIGNAL DISTRIBUTION")

    signal_data = pd.DataFrame({
        "Signal": ["BUY", "SELL", "WAIT"],
        "Count": [
            buy_count,
            sell_count,
            wait_count
        ]
    })

    st.bar_chart(
        signal_data.set_index("Signal")
    )

    # ==================================
    # FILTER
    # ==================================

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
            ["BUY", "SELL", "WAIT"],
            default=["BUY", "SELL", "WAIT"]
        )

    view = df.copy()

    if selected_status != "ALL":

        view = view[
            view["Data Status"] == selected_status
        ]

    view = view[
        view["Signal"].isin(selected_signals)
    ]

    # ==================================
    # RESULT TABLE
    # ==================================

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

    # ==================================
    # BUY STOCKS
    # ==================================

    st.divider()

    st.subheader("🟢 FRESH BUY STOCKS")

    buy_stocks = df[
        df["Signal"] == "BUY"
    ].copy()

    if not buy_stocks.empty:

        st.dataframe(
            buy_stocks[available_columns]
            if all(c in buy_stocks.columns for c in available_columns)
            else buy_stocks,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "No Fresh BUY signals available."
        )

    # ==================================
    # SELL STOCKS
    # ==================================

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

    # ==================================
    # DOWNLOAD CSV
    # ==================================

    st.divider()

    csv_data = df.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="⬇️ DOWNLOAD V3.1 CSV",
        data=csv_data,
        file_name="nifty200_v31_results.csv",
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

**Option B:** All stocks remain visible.
Original Signal is retained for analysis.
Only FRESH data can produce an actionable signal.
""")

st.caption(
    "NIFTY 200 AI SCANNER V3.1 | "
    "Yahoo Finance Free Data | "
    "Not investment advice"
    )
