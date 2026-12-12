
import pandas as pd
import numpy as np


# ==========================================
# NIFTY 200 AI SCANNER V2.6
# BREAKOUT + RETEST + FVG ENGINE
# ==========================================

def calculate_indicators(df):

    data = df.copy()

    data.columns = [
        str(c).title() for c in data.columns
    ]

    required = ["Open", "High", "Low", "Close", "Volume"]

    if not all(c in data.columns for c in required):
        return pd.DataFrame()

    data = data.dropna(subset=required)

    data["EMA9"] = data["Close"].ewm(span=9).mean()
    data["EMA21"] = data["Close"].ewm(span=21).mean()

    delta = data["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    data["RSI"] = 100 - (100 / (1 + rs))

    typical = (
        data["High"] +
        data["Low"] +
        data["Close"]
    ) / 3

    cumulative_volume = data["Volume"].cumsum()

    data["VWAP"] = (
        (typical * data["Volume"]).cumsum()
        / cumulative_volume.replace(0, np.nan)
    )

    data["AVG_VOLUME"] = (
        data["Volume"].rolling(20).mean()
    )

    data["REL_VOLUME"] = (
        data["Volume"] /
        data["AVG_VOLUME"].replace(0, np.nan)
    )

    return data


def detect_fvg(data):

    data["BULLISH_FVG"] = False
    data["BEARISH_FVG"] = False

    if len(data) < 3:
        return data

    for i in range(2, len(data)):

        # Bullish FVG
        if data["Low"].iloc[i] > data["High"].iloc[i-2]:
            data.loc[data.index[i], "BULLISH_FVG"] = True

        # Bearish FVG
        if data["High"].iloc[i] < data["Low"].iloc[i-2]:
            data.loc[data.index[i], "BEARISH_FVG"] = True

    return data


def scan_reversal(df):

    data = calculate_indicators(df)

    if len(data) < 30:
        return None

    data = detect_fvg(data)

    last = data.iloc[-1]

    previous = data.iloc[-2]

    resistance = data["High"].iloc[-21:-1].max()
    support = data["Low"].iloc[-21:-1].min()

    bullish_breakout = (
        last["Close"] > resistance
    )

    bearish_breakout = (
        last["Close"] < support
    )

    bullish_retest = (
        last["Low"] <= resistance * 1.0025
        and last["Close"] > resistance
    )

    bearish_retest = (
        last["High"] >= support * 0.9975
        and last["Close"] < support
    )

    bullish_trend = (
        last["EMA9"] > last["EMA21"]
        and last["Close"] > last["VWAP"]
    )

    bearish_trend = (
        last["EMA9"] < last["EMA21"]
        and last["Close"] < last["VWAP"]
    )

    volume_confirm = (
        pd.notna(last["REL_VOLUME"])
        and last["REL_VOLUME"] >= 1.5
    )

    bullish_score = sum([
        bullish_trend,
        bullish_breakout,
        bullish_retest,
        volume_confirm,
        last["RSI"] > 50,
        last["BULLISH_FVG"]
    ])

    bearish_score = sum([
        bearish_trend,
        bearish_breakout,
        bearish_retest,
        volume_confirm,
        last["RSI"] < 50,
        last["BEARISH_FVG"]
    ])

    signal = "WAIT"

    if bullish_score >= 4:
        signal = "BUY"

    elif bearish_score >= 4:
        signal = "SELL"

    return {
        "Price": round(float(last["Close"]), 2),
        "RSI": round(float(last["RSI"]), 2),
        "EMA9": round(float(last["EMA9"]), 2),
        "EMA21": round(float(last["EMA21"]), 2),
        "VWAP": round(float(last["VWAP"]), 2),
        "Rel_Volume": round(float(last["REL_VOLUME"]), 2),
        "Bullish_Score": bullish_score,
        "Bearish_Score": bearish_score,
        "Signal": signal
      }
  
