import streamlit as st
import pandas as pd
import requests
import yfinance as yf

from io import StringIO
from concurrent.futures import ThreadPoolExecutor, as_completed
from ai_confirmation_engine import confirm_signal

st.set_page_config(page_title="NIFTY 200 AI Scanner V2.6", page_icon="📈", layout="wide")
st.title("📈 NIFTY 200 AI SCANNER V2.6")
st.caption("3 Min + 5 Min | EMA | VWAP | RSI | Relative Volume | Breakout + Retest | FVG | Multi-Timeframe Confirmation")

NIFTY200_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv"
REQUIRED = ["Open", "High", "Low", "Close", "Volume"]

@st.cache_data(ttl=86400, show_spinner=False)
def load_nifty200_symbols():
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*"}
    response = requests.get(NIFTY200_URL, headers=headers, timeout=25)
    response.raise_for_status()
    df = pd.read_csv(StringIO(response.text))
    if "Symbol" not in df.columns:
        raise ValueError(f"Symbol column not found. CSV columns: {list(df.columns)}")
    return sorted(df["Symbol"].dropna().astype(str).str.strip().unique().tolist())


def normalise_yfinance_columns(df):
    if df is None or df.empty:
        return pd.DataFrame()
    data = df.copy()
    if isinstance(data.columns, pd.MultiIndex):
        matched = False
        for level in range(data.columns.nlevels):
            values = set(data.columns.get_level_values(level))
            if set(REQUIRED).issubset(values):
                data.columns = data.columns.get_level_values(level)
                matched = True
                break
        if not matched:
            return pd.DataFrame()
    data = data.loc[:, ~data.columns.duplicated()]
    if not set(REQUIRED).issubset(data.columns):
        return pd.DataFrame()
    data = data[REQUIRED].copy()
    for col in REQUIRED:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=REQUIRED)
    data = data[(data["Close"] > 0) & (data["High"] >= data["Low"])]
    if not isinstance(data.index, pd.DatetimeIndex):
        return pd.DataFrame()
    return data.sort_index()


def prepare_timeframe(raw, timeframe):
    data = normalise_yfinance_columns(raw)
    if data.empty:
        return pd.DataFrame()
    rule = "3min" if timeframe == "3 Min" else "5min"
    candles = data.resample(rule, label="right", closed="right").agg({
        "Open": "first", "High": "max", "Low": "min",
        "Close": "last", "Volume": "sum"
    }).dropna(subset=REQUIRED)
    # Conservative: discard latest candle because it may still be forming.
    if len(candles) > 1:
        candles = candles.iloc[:-1]
    return candles


def scan_stock(ticker):
    try:
        raw = yf.download(
            ticker, period="5d", interval="1m", progress=False,
            auto_adjust=False, threads=False, prepost=False
        )
        if raw is None or raw.empty:
            return {"Stock": ticker.replace(".NS", ""), "Signal": "NO DATA", "Reason": "Yahoo Finance returned no 1-minute data."}
        df3 = prepare_timeframe(raw, "3 Min")
        df5 = prepare_timeframe(raw, "5 Min")
        if len(df3) < 30 or len(df5) < 30:
            return {
                "Stock": ticker.replace(".NS", ""), "Signal": "INSUFFICIENT DATA",
                "3M Candles": len(df3), "5M Candles": len(df5),
                "Reason": "Need at least 30 completed candles per timeframe."
            }
        result = confirm_signal(df3, df5)
        d3 = result.get("3m_details", {}) or {}
        d5 = result.get("5m_details", {}) or {}
        return {
            "Stock": ticker.replace(".NS", ""),
            "Signal": result.get("signal", "WAIT"),
            "Direction": result.get("direction", ""),
            "Bull 3M": result.get("bullish_3m_score", 0),
            "Bull 5M": result.get("bullish_5m_score", 0),
            "Bear 3M": result.get("bearish_3m_score", 0),
            "Bear 5M": result.get("bearish_5m_score", 0),
            "3M RSI": d3.get("rsi"), "5M RSI": d5.get("rsi"),
            "3M Rel Volume": d3.get("rel_volume"), "5M Rel Volume": d5.get("rel_volume"),
            "3M FVG": d3.get("fvg"), "5M FVG": d5.get("fvg"),
            "Entry": result.get("entry"), "Stop Loss": result.get("stop_loss"),
            "Target 1": result.get("target_1"), "Target 2": result.get("target_2"),
            "Reason": result.get("reason", ""),
            "3M Candles": len(df3), "5M Candles": len(df5)
        }
    except Exception as exc:
        return {"Stock": ticker.replace(".NS", ""), "Signal": "ERROR", "Reason": str(exc)[:250]}


try:
    symbols = load_nifty200_symbols()
    tickers = [symbol + ".NS" for symbol in symbols]
    st.success(f"Successfully loaded {len(tickers)} NIFTY 200 stocks")
except Exception as exc:
    st.error(f"Stock Loading Error: {exc}")
    tickers = []

if tickers:
    c1, c2 = st.columns(2)
    c1.metric("NIFTY 200 Stocks", len(tickers))
    c2.metric("Engine", "V2.6 AI Confirmation")
    with st.expander("View NIFTY 200 Stocks"):
        st.dataframe(pd.DataFrame({"Stock": [x.replace(".NS", "") for x in tickers], "Yahoo Symbol": tickers}), use_container_width=True, hide_index=True)
    st.divider()
    st.subheader("⚙️ Scanner Settings")
    st.info("V2.6 evaluates BOTH 3-minute and 5-minute candles. BUY/SELL requires same-direction confirmation from both timeframes.")
    workers = st.slider("Parallel workers", 1, 8, 4, help="If Yahoo Finance throttles requests, reduce this to 2.")

    if st.button("🚀 START V2.6 AI SCANNER", type="primary", use_container_width=True):
        rows = []
        progress = st.progress(0)
        status = st.empty()
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(scan_stock, ticker): ticker for ticker in tickers}
            total = len(futures)
            for completed, future in enumerate(as_completed(futures), start=1):
                try:
                    rows.append(future.result())
                except Exception as exc:
                    ticker = futures[future]
                    rows.append({"Stock": ticker.replace(".NS", ""), "Signal": "ERROR", "Reason": str(exc)[:250]})
                progress.progress(completed / total)
                status.text(f"Scanning: {completed}/{total}")
        st.session_state["v26_results"] = pd.DataFrame(rows)
        progress.empty()
        status.empty()
        st.success("V2.6 scan completed.")

    if "v26_results" in st.session_state:
        results_df = st.session_state["v26_results"].copy()
        st.subheader("📊 V2.6 Scanner Results")
        counts = results_df["Signal"].value_counts()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("BUY", int(counts.get("BUY", 0)))
        c2.metric("SELL", int(counts.get("SELL", 0)))
        c3.metric("WAIT", int(counts.get("WAIT", 0)))
        errors = sum(int(counts.get(x, 0)) for x in ["NO DATA", "INSUFFICIENT DATA", "ERROR"])
        c4.metric("Data / Errors", errors)
        choice = st.selectbox("Filter results", ["All", "BUY", "SELL", "WAIT", "Data / Errors"])
        if choice in ["BUY", "SELL", "WAIT"]:
            view = results_df[results_df["Signal"] == choice]
        elif choice == "Data / Errors":
            view = results_df[results_df["Signal"].isin(["NO DATA", "INSUFFICIENT DATA", "ERROR"])]
        else:
            view = results_df
        sort_cols = [x for x in ["Bull 3M", "Bull 5M", "Bear 3M", "Bear 5M"] if x in view.columns]
        if sort_cols:
            view = view.sort_values(sort_cols, ascending=False)
        st.dataframe(view, use_container_width=True, hide_index=True)
        st.download_button(
            "📥 Download V2.6 Scanner CSV",
            data=results_df.to_csv(index=False).encode("utf-8"),
            file_name="nifty200_v26_scanner_results.csv",
            mime="text/csv", use_container_width=True
        )
else:
    st.warning("NIFTY 200 stock list is unavailable. Check the stock loader.")
