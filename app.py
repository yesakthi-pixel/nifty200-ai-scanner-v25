import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from zoneinfo import ZoneInfo
import time

st.set_page_config(page_title="NIFTY 200 AI Scanner V2.5", page_icon="📈", layout="wide")

st.title("📈 NIFTY 200 AI REVERSAL SCANNER V2.5")
st.caption("Breakout + Retest | Bullish & Bearish | 3-Minute + 5-Minute")

DEFAULT_SYMBOLS = """RELIANCE
HDFCBANK
ICICIBANK
SBIN
BHARTIARTL
INFY
TCS
ITC
LT
AXISBANK
KOTAKBANK
BAJFINANCE
MARUTI
SUNPHARMA
TATAMOTORS
TATASTEEL
JSWSTEEL
NTPC
POWERGRID
ONGC
ADANIENT
ADANIPORTS
ULTRACEMCO
TITAN
ASIANPAINT
HINDUNILVR
WIPRO
TECHM
HCLTECH
COALINDIA"""

@st.cache_data(ttl=180, show_spinner=False)
def download_data(symbol, timeframe):
    # Yahoo Finance has no native 3-minute interval. Build 3m candles from 1m data.
    if timeframe == "3m":
        raw = yf.download(symbol, period="5d", interval="1m", auto_adjust=True,
                          progress=False, threads=False, timeout=25)
    else:
        raw = yf.download(symbol, period="5d", interval="5m", auto_adjust=True,
                          progress=False, threads=False, timeout=25)
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.loc[:, ~raw.columns.duplicated()].copy()
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in raw.columns for c in needed):
        return pd.DataFrame()
    raw = raw[needed].apply(pd.to_numeric, errors="coerce").dropna(subset=["Close"])
    if timeframe == "3m":
        # Exchange session-aligned resampling in local market time.
        if raw.index.tz is None:
            raw.index = raw.index.tz_localize("UTC")
        raw.index = raw.index.tz_convert("Asia/Kolkata")
        raw = raw.between_time("09:15", "15:30")
        raw = raw.resample("3min", origin="start_day", offset="15min",
                           label="left", closed="left").agg({
            "Open": "first", "High": "max", "Low": "min",
            "Close": "last", "Volume": "sum"
        }).dropna(subset=["Close"])
    return raw

def indicators(df):
    d = df.copy()
    d["EMA9"] = d["Close"].ewm(span=9, adjust=False).mean()
    d["EMA21"] = d["Close"].ewm(span=21, adjust=False).mean()
    delta = d["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    ag = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    al = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = ag / al.replace(0, np.nan)
    d["RSI"] = 100 - (100 / (1 + rs))
    typical = (d["High"] + d["Low"] + d["Close"]) / 3
    session = pd.Series(d.index.date, index=d.index)
    d["VWAP"] = (typical * d["Volume"]).groupby(session).cumsum() / d["Volume"].groupby(session).cumsum().replace(0, np.nan)
    d["RelVolume"] = d["Volume"] / d["Volume"].rolling(20).mean().shift(1).replace(0, np.nan)
    tr = pd.concat([
        d["High"] - d["Low"],
        (d["High"] - d["Close"].shift()).abs(),
        (d["Low"] - d["Close"].shift()).abs()
    ], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    return d

def breakout_retest_signal(df, lookback=20, retest_window=6, tolerance=0.0025, min_relvol=1.5):
    d = indicators(df)
    if len(d) < max(lookback + retest_window + 25, 50):
        return None
    # Exclude the most recent candle because it may still be forming.
    d = d.iloc[:-1].copy()
    if len(d) < lookback + retest_window + 25:
        return None
    # Use completed candles only. Search for a breakout in the recent retest window.
    row = d.iloc[-1]
    prior_high = d["High"].shift(1).rolling(lookback).max()
    prior_low = d["Low"].shift(1).rolling(lookback).min()
    breakout_up = d["Close"] > prior_high
    breakout_down = d["Close"] < prior_low

    start = max(lookback, len(d) - retest_window - 1)
    bull = False
    bear = False
    level = np.nan
    for i in range(len(d)-1, start-1, -1):
        if pd.isna(prior_high.iloc[i]) or pd.isna(prior_low.iloc[i]):
            continue
        # A valid retest follows a breakout candle and is confirmed by the latest completed candle.
        if i < len(d)-1 and breakout_up.iloc[i]:
            breakout_level = float(prior_high.iloc[i])
            recent = d.iloc[i+1:]
            touched = (recent["Low"] <= breakout_level * (1 + tolerance)).any()
            held = row["Close"] >= breakout_level
            if touched and held:
                bull, level = True, breakout_level
                break
        if i < len(d)-1 and breakout_down.iloc[i]:
            breakout_level = float(prior_low.iloc[i])
            recent = d.iloc[i+1:]
            touched = (recent["High"] >= breakout_level * (1 - tolerance)).any()
            held = row["Close"] <= breakout_level
            if touched and held:
                bear, level = True, breakout_level
                break

    price, ema9, ema21 = [float(row[x]) for x in ["Close", "EMA9", "EMA21"]]
    rsi, vwap = float(row["RSI"]), float(row["VWAP"])
    relvol, atr = float(row["RelVolume"]), float(row["ATR"])
    bullish_confirm = [
        price > ema9, ema9 > ema21, price > vwap,
        50 < rsi < 75, relvol >= min_relvol,
        float(row["Close"]) > float(row["Open"])
    ]
    bearish_confirm = [
        price < ema9, ema9 < ema21, price < vwap,
        25 < rsi < 50, relvol >= min_relvol,
        float(row["Close"]) < float(row["Open"])
    ]
    buy_score, sell_score = sum(bullish_confirm), sum(bearish_confirm)
    signal = "WAIT"
    if bull and buy_score >= 5:
        signal = "FINAL BUY"
    elif bear and sell_score >= 5:
        signal = "FINAL SELL"

    entry = price
    if signal == "FINAL BUY":
        sl, t1, t2 = entry - atr, entry + 1.5*atr, entry + 2*atr
    elif signal == "FINAL SELL":
        sl, t1, t2 = entry + atr, entry - 1.5*atr, entry - 2*atr
    else:
        sl = t1 = t2 = np.nan

    return {
        "Stock": d.attrs.get("symbol", ""),
        "Price": round(price, 2), "Signal": signal,
        "BuyConfirm": f"{buy_score}/6", "SellConfirm": f"{sell_score}/6",
        "RSI": round(rsi, 1), "EMA9": round(ema9, 2),
        "EMA21": round(ema21, 2), "VWAP": round(vwap, 2),
        "RelVolume": round(relvol, 2), "BreakoutLevel": round(float(level), 2) if pd.notna(level) else None,
        "Entry": round(entry, 2) if signal != "WAIT" else None,
        "StopLoss": round(sl, 2) if signal != "WAIT" else None,
        "Target1": round(t1, 2) if signal != "WAIT" else None,
        "Target2": round(t2, 2) if signal != "WAIT" else None,
        "ATR": round(atr, 2)
    }

with st.sidebar:
    st.header("⚙️ Scanner Settings")
    tf_choice = st.multiselect("Timeframe", ["3m", "5m"], default=["3m", "5m"])
    direction = st.selectbox("Direction", ["Both", "Bullish only", "Bearish only"])
    symbols_text = st.text_area("NSE symbols (one per line, without .NS)", DEFAULT_SYMBOLS, height=300)
    uploaded = st.file_uploader("Optional: Upload NIFTY 200 CSV (SYMBOL column)", type=["csv"])
    scan_button = st.button("🚀 RUN SCANNER", type="primary", use_container_width=True)
    st.caption("Data source: Yahoo Finance via yfinance. 3m candles are resampled from 1m data.")

symbols = []
if uploaded is not None:
    try:
        u = pd.read_csv(uploaded)
        col = next((c for c in u.columns if c.strip().upper() in ["SYMBOL", "TICKER"]), None)
        if col:
            symbols = u[col].dropna().astype(str).str.strip().tolist()
    except Exception as e:
        st.error(f"CSV read error: {e}")
if not symbols:
    symbols = [s.strip().upper().replace(".NS", "") for s in symbols_text.splitlines() if s.strip()]
symbols = list(dict.fromkeys(symbols))
symbols = symbols[:200]

c1, c2, c3 = st.columns(3)
c1.metric("Stocks loaded", len(symbols))
c2.metric("Selected timeframes", len(tf_choice))
c3.metric("Market time", datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%d-%m-%Y %H:%M:%S"))

st.info("குறிப்பு: இது rule-based technical scanner; AI prediction அல்லது guaranteed buy/sell recommendation அல்ல. Order place செய்யாது. Live trading முன் signal-ஐ chart-ல் சரிபார்க்கவும்.")

if scan_button:
    if not symbols:
        st.warning("குறைந்தது ஒரு NSE symbol உள்ளிடவும்.")
    elif not tf_choice:
        st.warning("குறைந்தது ஒரு timeframe தேர்வு செய்யவும்.")
    else:
        all_results = []
        progress = st.progress(0)
        status = st.empty()
        tasks = [(sym, tf) for tf in tf_choice for sym in symbols]
        completed = 0
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = {}
            for sym, tf in tasks:
                ticker = sym + ".NS"
                futures[pool.submit(download_data, ticker, tf)] = (sym, tf)
            for future in as_completed(futures):
                sym, tf = futures[future]
                completed += 1
                status.write(f"Scanning {sym} ({tf}) — {completed}/{len(tasks)}")
                progress.progress(completed / len(tasks))
                try:
                    df = future.result()
                    if df.empty:
                        continue
                    result = breakout_retest_signal(df)
                    if result:
                        result["Stock"] = sym
                        result["Timeframe"] = tf
                        all_results.append(result)
                except Exception as e:
                    st.warning(f"{sym} {tf}: {str(e)[:120]}")
        progress.empty()
        status.empty()
        if all_results:
            out = pd.DataFrame(all_results)
            if direction == "Bullish only":
                out = out[out["Signal"] == "FINAL BUY"]
            elif direction == "Bearish only":
                out = out[out["Signal"] == "FINAL SELL"]
            out["_rank"] = out["Signal"].map({"FINAL BUY": 0, "FINAL SELL": 1, "WAIT": 2})
            out = out.sort_values(["_rank", "RelVolume"], ascending=[True, False]).drop(columns="_rank")
            buys = int((out["Signal"] == "FINAL BUY").sum())
            sells = int((out["Signal"] == "FINAL SELL").sum())
            waits = int((out["Signal"] == "WAIT").sum())
            a, b, c = st.columns(3)
            a.metric("FINAL BUY", buys)
            b.metric("FINAL SELL", sells)
            c.metric("WAIT", waits)
            st.subheader("Scanner Results")
            st.dataframe(out, use_container_width=True, hide_index=True)
            st.download_button("⬇️ Download CSV", out.to_csv(index=False).encode("utf-8"), "nifty200_v25_scan.csv", "text/csv")
        else:
            st.warning("இந்த scan-ல் valid data கிடைக்கவில்லை. Yahoo Finance rate limit / market closed / symbols சரிபார்க்கவும்.")
else:
    st.subheader("எப்படி பயன்படுத்துவது")
    st.markdown("""
    1. Sidebar-ல் NIFTY 200 CSV upload செய்யலாம்; இல்லையெனில் symbols பட்டியலை மாற்றலாம்.
    2. 3m, 5m அல்லது இரண்டையும் தேர்வு செய்யவும்.
    3. **RUN SCANNER** அழுத்தவும்.
    4. FINAL BUY / FINAL SELL முடிவுகளை chart-ல் உறுதிப்படுத்திய பிறகே trade செய்யவும்.
    """)
    st.caption("முதலில் சிறிய symbol பட்டியலுடன் சோதிக்கவும். Yahoo Finance data தாமதமாகவோ கிடைக்காமலோ இருக்கலாம்.")
