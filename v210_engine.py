
import pandas as pd
import numpy as np


# ==========================================
# NIFTY 200 AI SCANNER V2.10
# 5M TREND + 3M ENTRY CONFIRMATION
# ==========================================

def add_indicators(df):
    data = df.copy()

    if data.empty or len(data) < 30:
        return pd.DataFrame()

    data.columns = [str(c).title() for c in data.columns]

    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in data.columns for c in required):
        return pd.DataFrame()

    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data["EMA9"] = data["Close"].ewm(span=9, adjust=False).mean()
    data["EMA21"] = data["Close"].ewm(span=21, adjust=False).mean()

    delta = data["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    data["RSI"] = 100 - (100 / (1 + rs))

    typical = (
        data["High"] + data["Low"] + data["Close"]
    ) / 3

    volume_sum = data["Volume"].cumsum().replace(0, np.nan)
    data["VWAP"] = (
        (typical * data["Volume"]).cumsum() / volume_sum
    )

    data["Volume_Avg"] = (
        data["Volume"].rolling(20).mean()
    )

    data["Relative_Volume"] = (
        data["Volume"] / data["Volume_Avg"].replace(0, np.nan)
    )

    data["Previous_High"] = (
        data["High"].shift(1).rolling(20).max()
    )

    data["Previous_Low"] = (
        data["Low"].shift(1).rolling(20).min()
    )

    return data.dropna()


def get_v210_signal(df3, df5):
    result = {
        "Signal": "WAIT",
        "Trend": "SIDEWAYS",
        "Price": None,
        "RSI": None,
        "Relative_Volume": None,
        "Reason": "Insufficient data",
        "Score": 0
    }

    data3 = add_indicators(df3)
    data5 = add_indicators(df5)

    if len(data3) < 25 or len(data5) < 25:
        return result

    c3 = data3.iloc[-1]
    c5 = data5.iloc[-1]

    # 5-minute trend confirmation
    bullish_trend = (
        c5["EMA9"] > c5["EMA21"]
        and c5["Close"] > c5["VWAP"]
        and c5["RSI"] > 50
    )

    bearish_trend = (
        c5["EMA9"] < c5["EMA21"]
        and c5["Close"] < c5["VWAP"]
        and c5["RSI"] < 50
    )

    if bullish_trend:
        trend = "BULLISH"
    elif bearish_trend:
        trend = "BEARISH"
    else:
        trend = "SIDEWAYS"

    result.update({
        "Trend": trend,
        "Price": round(float(c3["Close"]), 2),
        "RSI": round(float(c3["RSI"]), 2),
        "Relative_Volume": round(
            float(c3["Relative_Volume"]), 2
        )
    })

    # 3-minute entry confirmation
    bullish_breakout = (
        c3["Close"] > c3["Previous_High"]
    )

    bearish_breakout = (
        c3["Close"] < c3["Previous_Low"]
    )

    bullish_entry = (
        bullish_trend
        and c3["EMA9"] > c3["EMA21"]
        and c3["Close"] > c3["VWAP"]
        and c3["RSI"] > 50
        and c3["Relative_Volume"] >= 1.5
        and bullish_breakout
    )

    bearish_entry = (
        bearish_trend
        and c3["EMA9"] < c3["EMA21"]
        and c3["Close"] < c3["VWAP"]
        and c3["RSI"] < 50
        and c3["Relative_Volume"] >= 1.5
        and bearish_breakout
    )

    if bullish_entry:
        result["Signal"] = "BUY"
        result["Score"] = 6
        result["Reason"] = (
            "5M Bullish Trend + 3M Breakout + Volume Confirmed"
        )

    elif bearish_entry:
        result["Signal"] = "SELL"
        result["Score"] = 6
        result["Reason"] = (
            "5M Bearish Trend + 3M Breakdown + Volume Confirmed"
        )

    else:
        result["Reason"] = (
            "Trend or 3M entry confirmation not satisfied"
        )

    return result
  
