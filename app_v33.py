
import streamlit as st
import pandas as pd
import requests

from io import StringIO
from datetime import datetime
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed

from scanner_engine import scan_stock

from nse_auto_engine import (
    fetch_latest_nse_bhavcopy,
    filter_nifty200,
    normalize_bhavcopy,
    compare_nse_yahoo
)


# ==========================================
# NIFTY 200 AI SCANNER V3.3
# ==========================================

IST = ZoneInfo("Asia/Kolkata")

NIFTY200_URL = (
    "https://www.niftyindices.com/IndexConstituent/"
    "ind_nifty200list.csv"
)

st.set_page_config(
    page_title="NIFTY 200 AI SCANNER V3.3",
    page_icon="📈",
    layout="wide"
)

st.title("📈 NIFTY 200 AI SCANNER V3.3")

st.caption(
    "3M/5M Scanner Engine | Yahoo Finance | "
    "NSE Auto Bhavcopy | Data Reference Validation"
)

st.info(
    "Yahoo Finance provides intraday data. "
    "NSE Bhavcopy provides official daily reference data. "
    "Neither source guarantees real-time intraday prices."
)


# ==========================================
# LOAD NIFTY 200 SYMBOLS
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
    "🚀 START NIFTY 200 SCAN",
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
                            "Reason": "Invalid scanner result"
                        }

                    result.setdefault("Stock", symbol)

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
            "Stock": "",
            "Signal": "WAIT",
            "Original Signal": "WAIT",
            "Data Status": "STALE",
            "BUY Score": 0,
            "SELL Score": 0
        }

        for col, default in defaults.items():

            if col not in df.columns:
                df[col] = default

        st.session_state["v33_results"] = df

        status.success(
            f"Scan completed: {len(df)} stocks"
        )

    except Exception as error:

        st.error(
            f"Scanner Error: {error}"
        )


# ==========================================
# SCANNER RESULTS
# ==========================================

if "v33_results" in st.session_state:

    df = st.session_state[
        "v33_results"
    ].copy()

    st.divider()

    st.header("📊 SCANNER SUMMARY")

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

    a, b, c = st.columns(3)

    a.metric("TOTAL STOCKS", total)
    b.metric("BUY", buy)
    c.metric("SELL", sell)

    d, e, f = st.columns(3)

    d.metric("WAIT", wait)
    e.metric("FRESH", fresh)
    f.metric("STALE", stale)

    st.caption(
        f"DELAYED DATA: {delayed} | "
        f"WAIT: {wait}"
    )

    st.subheader("📋 STOCK RESULTS")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ DOWNLOAD SCANNER CSV",
        df.to_csv(
            index=False
        ).encode("utf-8-sig"),
        "nifty200_v33_results.csv",
        "text/csv",
        use_container_width=True
    )


# ==========================================
# NSE AUTO DATA ENGINE
# ==========================================

st.divider()

st.header("🇮🇳 NSE AUTO DATA ENGINE")

st.caption(
    "Official NSE CM UDiFF Daily Bhavcopy"
)

if st.button(
    "🔄 FETCH LATEST NSE DATA",
    use_container_width=True
):

    try:

        with st.spinner(
            "Connecting to NSE and fetching Bhavcopy..."
        ):

            # Fetch official NSE data
            nse_raw = fetch_latest_nse_bhavcopy()

            # Load NIFTY 200 symbols
            symbols = load_symbols()

            # Filter NIFTY 200
            nse_filtered = filter_nifty200(
                nse_raw,
                symbols
            )

            st.session_state[
                "v33_nse_data"
            ] = nse_filtered

            st.session_state[
                "v33_nse_fetch_time"
            ] = datetime.now(IST).strftime(
                "%d-%m-%Y %H:%M:%S"
            )

            st.session_state[
                "v33_nse_source"
            ] = nse_raw.attrs.get(
                "source_url",
                "NSE Official Reports"
            )

        st.success(
            f"NSE Data Loaded: {len(nse_filtered)} stocks"
        )

    except Exception as error:

        st.error(
            f"NSE Auto Fetch Failed: {error}"
        )

        st.info(
            "NSE may block automated requests. "
            "Try the Manual CSV Upload option below."
        )


# ==========================================
# MANUAL NSE CSV FALLBACK
# ==========================================

st.subheader("📂 MANUAL NSE CSV UPLOAD")

uploaded_file = st.file_uploader(
    "Upload NSE CM UDiFF CSV file",
    type=["csv"],
    key="v33_nse_upload"
)

if uploaded_file is not None:

    try:

        with st.spinner("Reading NSE CSV..."):

            raw_df = pd.read_csv(
                uploaded_file,
                low_memory=False
            )

            normalized = normalize_bhavcopy(
                raw_df
            )

            symbols = load_symbols()

            filtered = filter_nifty200(
                normalized,
                symbols
            )

            st.session_state[
                "v33_nse_data"
            ] = filtered

            st.session_state[
                "v33_nse_fetch_time"
            ] = datetime.now(IST).strftime(
                "%d-%m-%Y %H:%M:%S"
            )

            st.session_state[
                "v33_nse_source"
            ] = "Manual CSV Upload"

        st.success(
            f"Manual NSE data loaded: {len(filtered)} stocks"
        )

    except Exception as error:

        st.error(
            f"CSV Processing Error: {error}"
        )


# ==========================================
# NSE DATA DISPLAY
# ==========================================

if "v33_nse_data" in st.session_state:

    nse_df = st.session_state[
        "v33_nse_data"
    ].copy()

    st.divider()

    st.header("📄 NSE DAILY BHAVCOPY")

    st.metric(
        "NIFTY 200 NSE MATCHED STOCKS",
        len(nse_df)
    )

    st.write(
        "Fetch Time:",
        st.session_state.get(
            "v33_nse_fetch_time",
            "Unavailable"
        )
    )

    st.write(
        "Source:",
        st.session_state.get(
            "v33_nse_source",
            "NSE"
        )
    )

    st.dataframe(
        nse_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ DOWNLOAD NSE DATA CSV",
        nse_df.to_csv(
            index=False
        ).encode("utf-8-sig"),
        "nifty200_nse_bhavcopy.csv",
        "text/csv",
        use_container_width=True
    )

    st.markdown(
        "[Open NSE Official Reports](https://www.nseindia.com/all-reports)"
    )


# ==========================================
# YAHOO VS NSE REFERENCE COMPARISON
# ==========================================

if (
    "v33_results" in st.session_state
    and "v33_nse_data" in st.session_state
):

    yahoo_df = st.session_state[
        "v33_results"
    ].copy()

    nse_df = st.session_state[
        "v33_nse_data"
    ].copy()

    st.divider()

    st.header(
        "📊 YAHOO vs NSE DAILY REFERENCE"
    )

    if "Price" not in yahoo_df.columns:

        st.warning(
            "Yahoo scanner result has no Price column. "
            "Comparison is unavailable."
        )

    else:

        try:

            comparison = compare_nse_yahoo(
                yahoo_df,
                nse_df
            )

            matched = int(
                comparison["NSE Match"].sum()
            )

            unmatched = (
                len(comparison) - matched
            )

            a, b = st.columns(2)

            a.metric("NSE MATCHED", matched)
            b.metric("NOT MATCHED", unmatched)

            st.dataframe(
                comparison,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "⬇️ DOWNLOAD VALIDATION CSV",
                comparison.to_csv(
                    index=False
                ).encode("utf-8-sig"),
                "nse_yahoo_v33_validation.csv",
                "text/csv",
                use_container_width=True
            )

        except Exception as error:

            st.error(
                f"Comparison Error: {error}"
            )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "NIFTY 200 AI SCANNER V3.3 | "
    "Yahoo Finance + NSE Official Daily Reference"
)

st.caption(
    "NSE Daily Close and Yahoo Intraday Price "
    "are different time references. "
    "Do not treat this comparison as live-price validation."
)

st.caption(
    "Technical screening only. "
    "Signals are not guaranteed trading recommendations."
    )
