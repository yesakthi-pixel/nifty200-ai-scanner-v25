
import streamlit as st
import pandas as pd
import yfinance as yf
import numpy as np

from concurrent.futures import ThreadPoolExecutor, as_completed

from universe_engine import get_top_200_volume_stocks
from v210_engine import get_v210_signal


# ==========================================
# NIFTY 200 AI SCANNER V2.10
# 5M TREND + 3M ENTRY CONFIRMATION
# ==========================================

st.set_page_config(
    page_title="NIFTY 200 AI Scanner V2.10",
    page_icon="📈",
    layout="wide"
)

st.title("📈 NIFTY 200 AI SCANNER V2.10")
st.caption(
    "5-Minute Trend + 3-Minute Entry Confirmation | "
    "BUY + SELL | EMA | VWAP | RSI | Volume | Breakout"
)

REQUIRED = ["Open", "High", "Low", "Close", "Volume"]


# ==========================================
# STOCK UNIVERSE
# ==========================================

@st.cache_data(ttl=3600, show_spinner=False)
def load_stocks():

    result = get_top_200_volume_stocks()

    if isinstance(result, pd.DataFrame):
        possible_cols = [
            "Ticker", "ticker", "Symbol",
            "symbol", "Stock", "stock"
        ]

        col = next(
            (c for c in possible_cols if c in result.columns),
            None
        )

        if col is None:
            raise ValueError(
                "Stock DataFrame-ல் Symbol/Ticker column இல்லை."
            )

        stocks = result[col].dropna().astype(str).tolist()

    elif isinstance(result, (list, tuple, set)):
        stocks = list(result)

    else:
        raise ValueError(
            "universe_engine returned unsupported data format."
        )

    tickers = []

    for stock in stocks:
        ticker = str(stock).strip().upper()

        if not ticker or ticker == "NAN":
            continue

        if not ticker.endswith(".NS"):
            ticker += ".NS"

        tickers.append(ticker)

    tickers = list(dict.fromkeys(tickers))

    if not tickers:
        raise ValueError("No stock symbols returned.")

    return tickers[:200]


# ==========================================
# YAHOO DATA NORMALISATION
# ==========================================

def normalise_data(raw):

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
            data[col], errors="coerce"
        )

    data = data.dropna(subset=REQUIRED)

    data = data[
        (data["Close"] > 0)
        & (data["High"] >= data["Low"])
    ]

    if not isinstance(data.index, pd.DatetimeIndex):
        return pd.DataFrame()

    return data.sort_index()


# ==========================================
# 1-MIN TO 3-MIN / 5-MIN
# ==========================================

def prepare_timeframe(raw, minutes):

    data = normalise_data(raw)

    if data.empty:
        return pd.DataFrame()

    rule = f"{minutes}min"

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

    candles = candles.dropna(subset=REQUIRED)

    # Remove latest possibly-forming candle
    if len(candles) > 1:
        candles = candles.iloc[:-1]

    return candles


# ==========================================
# SCAN ONE STOCK
# ==========================================

def scan_stock(ticker):

    stock_name = ticker.replace(".NS", "")

    try:

        raw = yf.download(
            ticker,
            period="5d",
            interval="1m",
            progress=False,
            auto_adjust=False,
            threads=False,
            prepost=False
        )

        if raw is None or raw.empty:

            return {
                "Stock": stock_name,
                "Signal": "NO DATA",
                "Reason": "Yahoo Finance data unavailable"
            }

        df3 = prepare_timeframe(raw, 3)
        df5 = prepare_timeframe(raw, 5)

        if len(df3) < 30 or len(df5) < 30:

            return {
                "Stock": stock_name,
                "Signal": "INSUFFICIENT DATA",
                "3M Candles": len(df3),
                "5M Candles": len(df5),
                "Reason": "Need at least 30 completed candles"
            }

        result = get_v210_signal(df3, df5)

        return {
            "Stock": stock_name,
            "Signal": result.get("Signal", "WAIT"),
            "Trend": result.get("Trend", ""),
            "Price": result.get("Price"),
            "RSI": result.get("RSI"),
            "Relative Volume": result.get("Relative_Volume"),
            "Score": result.get("Score", 0),
            "Reason": result.get("Reason", ""),
            "3M Candles": len(df3),
            "5M Candles": len(df5)
        }

    except Exception as exc:

        return {
            "Stock": stock_name,
            "Signal": "ERROR",
            "Reason": str(exc)[:200]
        }


# ==========================================
# LOAD STOCKS
# ==========================================

try:

    tickers = load_stocks()

    st.success(
        f"Successfully loaded {len(tickers)} stocks"
    )

except Exception as exc:

    st.error(f"Stock Loader Error: {exc}")
    st.stop()


# ==========================================
# DASHBOARD
# ==========================================

c1, c2, c3 = st.columns(3)

c1.metric("Stocks Loaded", len(tickers))
c2.metric("Timeframes", "3M + 5M")
c3.metric("Scanner Version", "V2.10")

with st.expander("View Stock Universe"):

    st.dataframe(
        pd.DataFrame({
            "Stock": [
                x.replace(".NS", "") for x in tickers
            ],
            "Yahoo Symbol": tickers
        }),
        use_container_width=True,
        hide_index=True
    )

st.divider()

st.subheader("⚙️ Scanner Settings")

workers = st.slider(
    "Parallel Workers",
    min_value=1,
    max_value=5,
    value=3
)

st.info(
    "5M Trend direction + 3M Entry confirmation. "
    "BUY / SELL signals require both timeframes to agree."
)

# ==========================================
# START SCANNER
# ==========================================

if st.button(
    "🚀 START V2.10 SCANNER",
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
            as_completed(futures), start=1
        ):

            try:
                rows.append(future.result())

            except Exception as exc:

                ticker = futures[future]

                rows.append({
                    "Stock": ticker.replace(".NS", ""),
                    "Signal": "ERROR",
                    "Reason": str(exc)[:200]
                })

            progress.progress(completed / total)

            status.text(
                f"Scanning stocks: {completed}/{total}"
            )

    results = pd.DataFrame(rows)

    if not results.empty:

        results = results.sort_values(
            by=["Score", "Relative Volume"],
            ascending=False,
            na_position="last"
        )

    st.session_state["v210_results"] = results

    progress.empty()
    status.empty()

    st.success("V2.10 Scanner Completed!")


# ==========================================
# DISPLAY RESULTS
# ==========================================

if "v210_results" in st.session_state:

    results = st.session_state["v210_results"].copy()

    st.divider()
    st.subheader("📊 V2.10 Scanner Results")

    counts = results["Signal"].value_counts()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("BUY", int(counts.get("BUY", 0)))
    c2.metric("SELL", int(counts.get("SELL", 0)))
    c3.metric("WAIT", int(counts.get("WAIT", 0)))

    error_count = int(
        results["Signal"].isin([
            "ERROR",
            "NO DATA",
            "INSUFFICIENT DATA"
        ]).sum()
    )

    c4.metric("Data Issues", error_count)

    choice = st.selectbox(
        "Filter Signals",
        [
            "ALL",
            "BUY",
            "SELL",
            "WAIT",
            "DATA ISSUES"
        ]
    )

    if choice == "BUY":
        view = results[results["Signal"] == "BUY"]

    elif choice == "SELL":
        view = results[results["Signal"] == "SELL"]

    elif choice == "WAIT":
        view = results[results["Signal"] == "WAIT"]

    elif choice == "DATA ISSUES":
        view = results[
            results["Signal"].isin([
                "ERROR",
                "NO DATA",
                "INSUFFICIENT DATA"
            ])
        ]

    else:
        view = results

    st.dataframe(
        view,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "📥 Download V2.10 CSV",
        data=results.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="nifty200_v210_scanner_results.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.caption(
        "Data source: Yahoo Finance. Intraday data may be delayed "
        "or unavailable. Signals are rule-based, not guaranteed "
        "trade recommendations."
      )
  
