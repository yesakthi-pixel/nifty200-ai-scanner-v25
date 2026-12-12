
import streamlit as st
import pandas as pd
import requests
import yfinance as yf

from io import StringIO
from concurrent.futures import ThreadPoolExecutor, as_completed

from ai_quality_engine import confirm_signal


# ==========================================
# NIFTY 200 AI SCANNER V2.7
# AI QUALITY + MULTI TIMEFRAME
# ==========================================

st.set_page_config(
    page_title="NIFTY 200 AI Scanner V2.7",
    page_icon="📈",
    layout="wide"
)

st.title("📈 NIFTY 200 AI SCANNER V2.7")

st.caption(
    "3M + 5M | AI Quality Filter | EMA | VWAP | RSI | "
    "Relative Volume | Breakout + Retest | FVG"
)

NIFTY200_URL = (
    "https://www.niftyindices.com/IndexConstituent/"
    "ind_nifty200list.csv"
)

REQUIRED = ["Open", "High", "Low", "Close", "Volume"]


# ==========================================
# STOCK LOADER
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
# YAHOO DATA NORMALIZATION
# ==========================================

def normalise_yfinance_columns(df):

    if df is None or df.empty:
        return pd.DataFrame()

    data = df.copy()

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
            data[col], errors="coerce"
        )

    data = data.dropna(subset=REQUIRED)

    data = data[
        (data["Close"] > 0) &
        (data["High"] >= data["Low"])
    ]

    if not isinstance(data.index, pd.DatetimeIndex):
        return pd.DataFrame()

    return data.sort_index()


# ==========================================
# TIMEFRAME PREPARATION
# ==========================================

def prepare_timeframe(raw, timeframe):

    data = normalise_yfinance_columns(raw)

    if data.empty:
        return pd.DataFrame()

    rule = "3min" if timeframe == "3 Min" else "5min"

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
    }).dropna(subset=REQUIRED)

    # Remove latest possibly forming candle
    if len(candles) > 1:
        candles = candles.iloc[:-1]

    return candles


# ==========================================
# STOCK SCANNER
# ==========================================

def scan_stock(ticker):

    stock = ticker.replace(".NS", "")

    try:

        raw = yf.download(
            ticker,
            period="5d",
            interval="1m",
            progress=False,
            auto_adjust=False,
            threads=False,
            prepost=False,
            timeout=20
        )

        if raw is None or raw.empty:

            return {
                "Stock": stock,
                "Signal": "NO DATA",
                "Data Status": "INVALID",
                "Reason": "Yahoo Finance returned no data"
            }

        df3 = prepare_timeframe(raw, "3 Min")
        df5 = prepare_timeframe(raw, "5 Min")

        if len(df3) < 50 or len(df5) < 50:

            return {
                "Stock": stock,
                "Signal": "INSUFFICIENT DATA",
                "Data Status": "INVALID",
                "3M Candles": len(df3),
                "5M Candles": len(df5),
                "Reason": "Need at least 50 completed candles"
            }

        result = confirm_signal(df3, df5)

        signal = result.get("signal", "WAIT")
        strength = result.get("strength", "NO TRADE")

        return {

            "Stock": stock,

            "Signal": signal,

            "Strength": strength,

            "Direction": result.get(
                "direction", "NEUTRAL"
            ),

            "Confidence": result.get(
                "confidence", 0
            ),

            "Bull 3M Score": result.get(
                "bullish_3m_score", 0
            ),

            "Bull 5M Score": result.get(
                "bullish_5m_score", 0
            ),

            "Bear 3M Score": result.get(
                "bearish_3m_score", 0
            ),

            "Bear 5M Score": result.get(
                "bearish_5m_score", 0
            ),

            "Entry": result.get("entry"),

            "Stop Loss": result.get("stop_loss"),

            "Target 1": result.get("target_1"),

            "Target 2": result.get("target_2"),

            "Risk Reward": result.get("risk_reward"),

            "Data Status": result.get(
                "data_status", "UNKNOWN"
            ),

            "3M Candles": len(df3),

            "5M Candles": len(df5),

            "Reason": result.get("reason", "")

        }

    except Exception as exc:

        return {
            "Stock": stock,
            "Signal": "ERROR",
            "Data Status": "INVALID",
            "Reason": str(exc)[:250]
        }


# ==========================================
# LOAD STOCKS
# ==========================================

try:

    symbols = load_nifty200_symbols()

    tickers = [
        symbol + ".NS"
        for symbol in symbols
    ]

    st.success(
        f"Successfully loaded {len(tickers)} NIFTY 200 stocks"
    )

except Exception as exc:

    st.error(f"Stock Loader Error: {exc}")

    tickers = []


# ==========================================
# DASHBOARD
# ==========================================

if tickers:

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "NIFTY 200 Stocks",
        len(tickers)
    )

    c2.metric(
        "Engine",
        "V2.7 AI Quality"
    )

    c3.metric(
        "Timeframes",
        "3M + 5M"
    )

    with st.expander("View NIFTY 200 Stocks"):

        st.dataframe(
            pd.DataFrame({
                "Stock": [
                    x.replace(".NS", "")
                    for x in tickers
                ],
                "Yahoo Symbol": tickers
            }),
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    st.subheader("⚙️ Scanner Settings")

    st.info(
        "V2.7 checks 3M and 5M confirmation. "
        "Strong BUY/SELL requires high scores and "
        "Relative Volume confirmation."
    )

    workers = st.slider(
        "Parallel Workers",
        1,
        8,
        3,
        help="Reduce workers if Yahoo Finance throttles requests."
    )

    # ======================================
    # START SCANNER
    # ======================================

    if st.button(
        "🚀 START V2.7 AI QUALITY SCANNER",
        type="primary",
        use_container_width=True
    ):

        rows = []

        progress = st.progress(0)

        status = st.empty()

        with ThreadPoolExecutor(
            max_workers=workers
        ) as executor:

            futures = {
                executor.submit(scan_stock, ticker): ticker
                for ticker in tickers
            }

            total = len(futures)

            for completed, future in enumerate(
                as_completed(futures),
                start=1
            ):

                try:
                    rows.append(future.result())

                except Exception as exc:

                    ticker = futures[future]

                    rows.append({
                        "Stock": ticker.replace(".NS", ""),
                        "Signal": "ERROR",
                        "Data Status": "INVALID",
                        "Reason": str(exc)[:250]
                    })

                progress.progress(
                    completed / total
                )

                status.text(
                    f"Scanning {completed}/{total}"
                )

        results_df = pd.DataFrame(rows)

        st.session_state["v27_results"] = results_df

        progress.empty()
        status.empty()

        st.success(
            "V2.7 Scanner Completed Successfully!"
        )


    # ======================================
    # RESULTS
    # ======================================

    if "v27_results" in st.session_state:

        results_df = st.session_state[
            "v27_results"
        ].copy()

        st.divider()

        st.subheader("📊 V2.7 AI Scanner Results")

        counts = results_df["Signal"].value_counts()

        strong_buy = (
            (results_df["Strength"] == "STRONG BUY").sum()
            if "Strength" in results_df else 0
        )

        strong_sell = (
            (results_df["Strength"] == "STRONG SELL").sum()
            if "Strength" in results_df else 0
        )

        buy = int(counts.get("BUY", 0))
        sell = int(counts.get("SELL", 0))
        wait = int(counts.get("WAIT", 0))

        errors = int(
            results_df["Signal"].isin([
                "NO DATA",
                "INSUFFICIENT DATA",
                "ERROR"
            ]).sum()
        )

        # TOP METRICS

        a, b, c = st.columns(3)

        a.metric("Strong BUY", strong_buy)
        b.metric("Strong SELL", strong_sell)
        c.metric("Normal BUY", buy - strong_buy)

        d, e, f = st.columns(3)

        d.metric("Normal SELL", sell - strong_sell)
        e.metric("WAIT", wait)
        f.metric("Data Errors", errors)

        st.divider()

        # FILTER

        choice = st.selectbox(
            "Filter Scanner Results",
            [
                "All",
                "STRONG BUY",
                "STRONG SELL",
                "BUY",
                "SELL",
                "WAIT",
                "Data Errors"
            ]
        )

        if choice == "STRONG BUY":

            view = results_df[
                results_df["Strength"] == "STRONG BUY"
            ]

        elif choice == "STRONG SELL":

            view = results_df[
                results_df["Strength"] == "STRONG SELL"
            ]

        elif choice in ["BUY", "SELL", "WAIT"]:

            view = results_df[
                results_df["Signal"] == choice
            ]

        elif choice == "Data Errors":

            view = results_df[
                results_df["Signal"].isin([
                    "NO DATA",
                    "INSUFFICIENT DATA",
                    "ERROR"
                ])
            ]

        else:

            view = results_df

        if "Confidence" in view.columns:

            view = view.sort_values(
                "Confidence",
                ascending=False
            )

        st.dataframe(
            view,
            use_container_width=True,
            hide_index=True
        )

        # ==================================
        # DATA QUALITY
        # ==================================

        st.divider()

        st.subheader("🔍 Data Quality Report")

        if "Data Status" in results_df.columns:

            valid = int(
                (results_df["Data Status"] == "OK").sum()
            )

            invalid = int(
                (results_df["Data Status"] != "OK").sum()
            )

            q1, q2, q3 = st.columns(3)

            q1.metric("Valid Data", valid)
            q2.metric("Invalid Data", invalid)
            q3.metric(
                "Total Scanned",
                len(results_df)
            )

        # ==================================
        # CSV DOWNLOAD
        # ==================================

        st.divider()

        st.download_button(
            "📥 Download V2.7 Scanner CSV",

            data=results_df.to_csv(
                index=False
            ).encode("utf-8"),

            file_name="nifty200_v27_scanner_results.csv",

            mime="text/csv",

            use_container_width=True
        )

else:

    st.warning(
        "NIFTY 200 stock list unavailable. "
        "Please check stock loader."
        )
    
