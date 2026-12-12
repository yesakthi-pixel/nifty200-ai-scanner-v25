"""
NIFTY 200 AI SCANNER V2.6
AI Confirmation Engine (rule-based scoring; not a trained ML model)

Designed as a NEW module beside app.py:
    ai_confirmation_engine.py

Input:
    df3: 3-minute OHLCV DataFrame
    df5: 5-minute OHLCV DataFrame

Required columns (case-insensitive): Open, High, Low, Close, Volume
The caller should pass completed candles only. If the latest candle may still be
forming, remove it before calling this module.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def _normalise_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean OHLCV copy with standard column names."""
    if df is None or df.empty:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)

    data = df.copy()
    rename = {}
    for col in data.columns:
        key = str(col).strip().lower()
        mapping = {
            "open": "Open", "high": "High", "low": "Low",
            "close": "Close", "volume": "Volume",
        }
        if key in mapping:
            rename[col] = mapping[key]
    data = data.rename(columns=rename)

    missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}")

    data = data[REQUIRED_COLUMNS].copy()
    for col in REQUIRED_COLUMNS:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=["Open", "High", "Low", "Close"])
    data["Volume"] = data["Volume"].fillna(0).clip(lower=0)
    data = data[(data["High"] >= data["Low"]) & (data["Close"] > 0)]
    return data


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    result = 100 - (100 / (1 + rs))
    return result.fillna(50)


def _add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    data = _normalise_ohlcv(df)
    if data.empty:
        return data

    data["EMA9"] = data["Close"].ewm(span=9, adjust=False).mean()
    data["EMA21"] = data["Close"].ewm(span=21, adjust=False).mean()
    data["RSI"] = _rsi(data["Close"], 14)

    previous_close = data["Close"].shift(1)
    tr = pd.concat(
        [
            data["High"] - data["Low"],
            (data["High"] - previous_close).abs(),
            (data["Low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    data["ATR"] = tr.ewm(alpha=1 / 14, min_periods=5, adjust=False).mean()

    typical = (data["High"] + data["Low"] + data["Close"]) / 3
    # Intraday cumulative VWAP; reset by date when a DatetimeIndex is available.
    if isinstance(data.index, pd.DatetimeIndex):
        dates = pd.Series(data.index.date, index=data.index)
        pv = typical * data["Volume"]
        cumulative_pv = pv.groupby(dates).cumsum()
        cumulative_volume = data["Volume"].groupby(dates).cumsum().replace(0, np.nan)
        data["VWAP"] = cumulative_pv / cumulative_volume
    else:
        data["VWAP"] = (
            (typical * data["Volume"]).cumsum()
            / data["Volume"].cumsum().replace(0, np.nan)
        )

    avg_volume = data["Volume"].rolling(20, min_periods=5).mean()
    data["RelVolume"] = data["Volume"] / avg_volume.replace(0, np.nan)
    data["RelVolume"] = data["RelVolume"].replace([np.inf, -np.inf], np.nan).fillna(0)
    return data


def _fvg_state(data: pd.DataFrame) -> str:
    """Check whether the latest candle overlaps a recent 3-candle FVG zone."""
    if len(data) < 3:
        return "NONE"

    recent = data.tail(12)
    latest = recent.iloc[-1]
    for i in range(len(recent) - 1, 1, -1):
        first = recent.iloc[i - 2]
        third = recent.iloc[i]

        # Bullish FVG: current/third candle low above first candle high.
        bull_low, bull_high = float(first["High"]), float(third["Low"])
        if bull_high > bull_low and latest["Low"] <= bull_high and latest["High"] >= bull_low:
            if latest["Close"] >= bull_low:
                return "BULLISH"

        # Bearish FVG: current/third candle high below first candle low.
        bear_low, bear_high = float(third["High"]), float(first["Low"])
        if bear_high > bear_low and latest["High"] >= bear_low and latest["Low"] <= bear_high:
            if latest["Close"] <= bear_high:
                return "BEARISH"
    return "NONE"


def _breakout_retest(data: pd.DataFrame, direction: str,
                     lookback: int = 20, retest_window: int = 6) -> bool:
    """Simple recent breakout followed by a retest/hold check."""
    if len(data) < lookback + retest_window + 2:
        return False

    # Exclude the latest candle from the reference range.
    prior = data.iloc[-(lookback + retest_window + 1):-1]
    recent = data.tail(retest_window + 1)
    level_window = data.iloc[-(lookback + retest_window + 1):-retest_window]
    if level_window.empty:
        return False

    if direction == "BULLISH":
        level = float(level_window["High"].max())
        broke = bool((recent["Close"] > level).any())
        held = float(recent.iloc[-1]["Close"]) >= level * 0.9975
        touched = float(recent["Low"].min()) <= level * 1.0025
        return broke and touched and held

    level = float(level_window["Low"].min())
    broke = bool((recent["Close"] < level).any())
    held = float(recent.iloc[-1]["Close"]) <= level * 1.0025
    touched = float(recent["High"].max()) >= level * 0.9975
    return broke and touched and held


def _score_timeframe(data: pd.DataFrame, direction: str) -> dict:
    if len(data) < 30:
        return {"score": 0, "checks": {}, "fvg": "NONE", "breakout_retest": False}

    last = data.iloc[-1]
    checks = {
        "EMA": bool(last["EMA9"] > last["EMA21"]) if direction == "BULLISH"
               else bool(last["EMA9"] < last["EMA21"]),
        "VWAP": bool(last["Close"] > last["VWAP"]) if direction == "BULLISH"
                else bool(last["Close"] < last["VWAP"]),
        "RSI": bool(52 <= last["RSI"] <= 72) if direction == "BULLISH"
               else bool(28 <= last["RSI"] <= 48),
        "VOLUME": bool(last["RelVolume"] >= 1.5),
    }

    br = _breakout_retest(data, direction)
    fvg = _fvg_state(data)
    checks["BREAKOUT_RETEST"] = br
    checks["FVG"] = fvg == direction

    weights = {
        "EMA": 20, "VWAP": 15, "RSI": 10,
        "VOLUME": 15, "BREAKOUT_RETEST": 25, "FVG": 15,
    }
    score = sum(weights[k] for k, passed in checks.items() if passed)
    return {
        "score": int(score),
        "checks": checks,
        "fvg": fvg,
        "breakout_retest": br,
        "rsi": round(float(last["RSI"]), 2),
        "rel_volume": round(float(last["RelVolume"]), 2),
        "close": float(last["Close"]),
        "vwap": round(float(last["VWAP"]), 2) if pd.notna(last["VWAP"]) else np.nan,
        "ema9": round(float(last["EMA9"]), 2),
        "ema21": round(float(last["EMA21"]), 2),
        "atr": float(last["ATR"]) if pd.notna(last["ATR"]) else 0.0,
    }


def _trade_levels(data: pd.DataFrame, direction: str) -> dict:
    last = data.iloc[-1]
    entry = float(last["Close"])
    atr = float(last["ATR"]) if pd.notna(last["ATR"]) else 0.0
    recent_low = float(data.tail(7)["Low"].min())
    recent_high = float(data.tail(7)["High"].max())

    # Use the wider of recent swing protection and 1x ATR.
    if direction == "BULLISH":
        sl = min(recent_low, entry - atr) if atr > 0 else recent_low
        risk = max(entry - sl, entry * 0.002)
        sl = entry - risk
        return {
            "entry": round(entry, 2), "stop_loss": round(sl, 2),
            "target_1": round(entry + 2 * risk, 2),
            "target_2": round(entry + 3 * risk, 2),
            "risk_per_share": round(risk, 2),
        }

    sl = max(recent_high, entry + atr) if atr > 0 else recent_high
    risk = max(sl - entry, entry * 0.002)
    sl = entry + risk
    return {
        "entry": round(entry, 2), "stop_loss": round(sl, 2),
        "target_1": round(entry - 2 * risk, 2),
        "target_2": round(entry - 3 * risk, 2),
        "risk_per_share": round(risk, 2),
    }


def confirm_signal(df3: pd.DataFrame, df5: pd.DataFrame) -> dict:
    """
    Main V2.6 function.
    3-minute = early signal; 5-minute = confirmation.
    Returns BUY / SELL / WAIT plus scores, checks and indicative levels.
    """
    d3 = _add_indicators(df3)
    d5 = _add_indicators(df5)

    if len(d3) < 30 or len(d5) < 30:
        return {
            "signal": "WAIT",
            "reason": "குறைந்தது 30 completed candles ஒவ்வொரு timeframe-க்கும் தேவை.",
            "bullish_3m_score": 0, "bullish_5m_score": 0,
            "bearish_3m_score": 0, "bearish_5m_score": 0,
        }

    bull3 = _score_timeframe(d3, "BULLISH")
    bull5 = _score_timeframe(d5, "BULLISH")
    bear3 = _score_timeframe(d3, "BEARISH")
    bear5 = _score_timeframe(d5, "BEARISH")

    # Require direction agreement. A 3m-only setup is an early watch, not a trade signal.
    if bull3["score"] >= 65 and bull5["score"] >= 60:
        signal, direction = "BUY", "BULLISH"
        reason = "3m setup + 5m bullish confirmation கிடைத்துள்ளது."
        levels = _trade_levels(d5, direction)
    elif bear3["score"] >= 65 and bear5["score"] >= 60:
        signal, direction = "SELL", "BEARISH"
        reason = "3m setup + 5m bearish confirmation கிடைத்துள்ளது."
        levels = _trade_levels(d5, direction)
    elif bull3["score"] >= 65 and bull5["score"] < 60:
        signal, direction = "WAIT", "BULLISH"
        reason = "3m bullish setup உள்ளது; 5m confirmation காத்திருக்கவும்."
        levels = {}
    elif bear3["score"] >= 65 and bear5["score"] < 60:
        signal, direction = "WAIT", "BEARISH"
        reason = "3m bearish setup உள்ளது; 5m confirmation காத்திருக்கவும்."
        levels = {}
    else:
        signal, direction = "WAIT", "NEUTRAL"
        reason = "தேவையான multi-timeframe confirmation இல்லை."
        levels = {}

    return {
        "signal": signal,
        "direction": direction,
        "reason": reason,
        "bullish_3m_score": bull3["score"],
        "bullish_5m_score": bull5["score"],
        "bearish_3m_score": bear3["score"],
        "bearish_5m_score": bear5["score"],
        "3m_details": bull3 if direction == "BULLISH" else bear3 if direction == "BEARISH" else {},
        "5m_details": bull5 if direction == "BULLISH" else bear5 if direction == "BEARISH" else {},
        **levels,
    }


def scan_universe(stock_data: dict) -> pd.DataFrame:
    """
    Optional helper:
        stock_data = {"RELIANCE": {"3m": df3, "5m": df5}, ...}
    Returns one row per symbol. Data retrieval is intentionally left to app.py.
    """
    rows = []
    for symbol, frames in stock_data.items():
        try:
            result = confirm_signal(frames["3m"], frames["5m"])
            rows.append({
                "Symbol": symbol,
                "Signal": result.get("signal", "WAIT"),
                "Direction": result.get("direction", ""),
                "Bull 3m": result.get("bullish_3m_score", 0),
                "Bull 5m": result.get("bullish_5m_score", 0),
                "Bear 3m": result.get("bearish_3m_score", 0),
                "Bear 5m": result.get("bearish_5m_score", 0),
                "Entry": result.get("entry", np.nan),
                "Stop Loss": result.get("stop_loss", np.nan),
                "Target 1": result.get("target_1", np.nan),
                "Target 2": result.get("target_2", np.nan),
                "Reason": result.get("reason", ""),
            })
        except Exception as exc:
            rows.append({"Symbol": symbol, "Signal": "ERROR", "Reason": str(exc)})
    return pd.DataFrame(rows)
      
