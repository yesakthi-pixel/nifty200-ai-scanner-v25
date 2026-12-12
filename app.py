
import streamlit as st
import pandas as pd
import requests
import yfinance as yf

from io import StringIO
from concurrent.futures import ThreadPoolExecutor, as_completed

from scanner_engine import scan_reversal


# =====================================
# NIFTY 200 AI SCANNER V2.6
# =====================================

st.set_page_config(
    page_title="NIFTY 200 AI Scanner V2.6",
    page_icon="📈",
    layout="wide"
)

st.title("📈 NIFTY 200 AI REVERSAL SCANNER V2.6")

st.caption(
    "3 Min + 5 Min | Breakout + Retest | FVG | VWAP"
)


# =====================================
# NIFTY 200 AUTO STOCK LOADER
# =====================================

NIFTY200_URL = (
    "https://www.niftyindices.com/IndexConstituent/"
    "ind_nifty200list.csv"
)


@st.cache_data(ttl=86400)
def load_nifty200_symbols():

    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "text/csv,*/*"
    }

    response = requests.get(
        NIFTY200_URL,
        headers=headers,
        timeout=20
    )

    response.raise_for_status()

    df = pd.read_csv(StringIO(response.text))

    if "Symbol" not in df.columns:
        raise ValueError("Symbol column not found")

    return sorted(
        df["Symbol"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )


# =====================================
# RESAMPLE 1-MIN DATA
# =====================================

def prepare_timeframe(df, timeframe):

    if df is None or df.empty:
        return pd.DataFrame()

    data = df.copy()

    if isinstance(data.columns, pd.MultiIndex):

        for level in range(data.columns.nlevels):

            values = set(
                data.columns.get_level_values(level)
            )

            if {"Open", "High", "Low", "Close", "Volume"}.issubset(values):

                data.columns = data.columns.get_level_values(level)
                break

    data = data.loc[:, ~data.columns.duplicated()]

    required = [
        "Open", "High", "Low", "Close", "Volume"
    ]

    if not all(c in data.columns for c in required):
        return pd.DataFrame()

    data = data[required].copy()

    data = data.dropna(subset=required)

    if timeframe == "3 Min":
        rule = "3min"

    else:
        rule = "5min"

    candles = data.resample(
        rule,
        label="right",
        closed="right"
    ).agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum"
    })

    candles = candles.dropna()

    # Exclude potentially incomplete latest candle
    if len(candles) > 1:
        candles = candles.iloc[:-1]

    return candles


# =====================================
# FETCH DATA + SCAN
# =====================================

def scan_stock(ticker):

    results = []

    try:

        raw = yf.download(
            ticker,
            period="5d",
            interval="1m",
            progress=False,
            auto_adjust=False,
            threads=False
        )

        if raw is None or raw.empty:
            return results

        for timeframe in ["3 Min", "5 Min"]:

            candles = prepare_timeframe(
                raw,
                timeframe
            )

            if len(candles) < 30:
                continue

            signal = scan_reversal(candles)

            if signal:

                signal["Stock"] = ticker.replace(".NS", "")
                signal["Timeframe"] = timeframe

                results.append(signal)

    except Exception:
        pass

    return results


# =====================================
# LOAD STOCKS
# =====================================

try:

    nifty200_symbols = load_nifty200_symbols()

    tickers = [
        symbol + ".NS"
        for symbol in nifty200_symbols
    ]

    st.success(
        f"Successfully loaded {len(tickers)} stocks"
    )

except Exception as e:

    st.error(f"Stock Loading Error: {e}")

    tickers = []


# =====================================
# DASHBOARD
# =====================================

if tickers:

    st.metric(
        "NIFTY 200 Stocks",
        len(tickers)
    )

    with st.expander("View All Stocks"):

        st.dataframe(
            pd.DataFrame({
                "Stock": [
                    x.replace(".NS", "")
                    for x in tickers
                ],
                "Yahoo Symbol": tickers
            }),
            use_container_width=True
        )

    st.divider()

    st.subheader("⚙️ Scanner Settings")

    timeframe_choice = st.selectbox(
        "Select Timeframe",
        ["Both", "3 Min", "5 Min"]
    )

    if st.button(
        "🚀 START AI SCANNER",
        type="primary",
        use_container_width=True
    ):

        all_results = []

        progress = st.progress(0)

        status = st.empty()

        with ThreadPoolExecutor(max_workers=8) as executor:

            futures = {
                executor.submit(scan_stock, ticker): ticker
                for ticker in tickers
            }

            completed = 0

            for future in as_completed(futures):

                completed += 1

                try:
                    all_results.extend(future.result())

                except Exception:
                    pass

                progress.progress(
                    completed / len(tickers)
                )

                status.text(
                    f"Scanning: {completed}/{len(tickers)}"
                )

        results_df = pd.DataFrame(all_results)

        if not results_df.empty:

            if timeframe_choice != "Both":

                results_df = results_df[
                    results_df["Timeframe"] == timeframe_choice
                ]

            if not results_df.empty:

                st.success(
                    f"Scanner completed! "
                    f"{len(results_df)} signals generated."
                )

                st.subheader("📊 Scanner Results")

                buy_count = (
                    results_df["Signal"] == "BUY"
                ).sum()

                sell_count = (
                    results_df["Signal"] == "SELL"
                ).sum()

                wait_count = (
                    results_df["Signal"] == "WAIT"
                ).sum()

                col1, col2, col3 = st.columns(3)

                col1.metric("BUY", int(buy_count))
                col2.metric("SELL", int(sell_count))
                col3.metric("WAIT", int(wait_count))

                st.dataframe(
                    results_df.sort_values(
                        by="Bullish_Score",
                        ascending=False
                    ),
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "📥 Download Scanner CSV",
                    data=results_df.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="nifty200_scanner_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )

            else:

                st.warning(
                    "No results for selected timeframe."
                )

        else:

            st.warning(
                "No signals generated. Check market data availability."
            )

        progress.empty()
        status.empty()

    else:

        st.info(
            "Press START AI SCANNER to scan NIFTY 200 stocks."
        )
        
