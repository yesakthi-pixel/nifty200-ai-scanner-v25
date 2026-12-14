
import pandas as pd
import numpy as np


# ==========================================
# NIFTY 200 SCANNER V3.0
# EMA + VWAP + RSI + VOLUME
# ==========================================

VOLUME_MULTIPLIER = 1.5
RSI_PERIOD = 14
VOLUME_LOOKBACK = 20


# ==========================================
# INDICATOR CALCULATION
# ==========================================

def calculate_indicators(df):

    data = df.copy()

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data.columns = [
        str(c).strip().title()
        for c in data.columns
    ]

    required = [
        "Open", "High", "Low",
        "Close", "Volume"
    ]

    if not all(c in data.columns for c in required):
        return pd.DataFrame()

    for col in required:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    data = data.dropna(subset=required)
    data = data.sort_index()

    if len(data) < 30:
        return pd.DataFrame()

    # EMA 9
    data["EMA9"] = data["Close"].ewm(
        span=9,
        adjust=False
    ).mean()

    # EMA 21
    data["EMA21"] = data["Close"].ewm(
        span=21,
        adjust=False
    ).mean()

    # RSI 14
    delta = data["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / RSI_PERIOD,
        adjust=False,
        min_periods=RSI_PERIOD
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / RSI_PERIOD,
        adjust=False,
        min_periods=RSI_PERIOD
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    data["RSI"] = 100 - (100 / (1 + rs))

    data.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "RSI"
    ] = 100

    data.loc[
        (avg_gain == 0) & (avg_loss > 0),
        "RSI"
    ] = 0

    data.loc[
        (avg_gain == 0) & (avg_loss == 0),
        "RSI"
    ] = 50

    # SESSION VWAP
    typical_price = (
        data["High"] +
        data["Low"] +
        data["Close"]
    ) / 3

    if not isinstance(data.index, pd.DatetimeIndex):
        return pd.DataFrame()

    session = pd.Series(
        data.index.date,
        index=data.index
    )

    price_volume = typical_price * data["Volume"]

    cumulative_pv = price_volume.groupby(
        session
    ).cumsum()

    cumulative_volume = data["Volume"].groupby(
        session
    ).cumsum()

    data["VWAP"] = (
        cumulative_pv /
        cumulative_volume.replace(0, np.nan)
    )

    # Previous 20 candles average volume
    data["AVG_VOLUME"] = (
        data["Volume"]
        .shift(1)
        .rolling(VOLUME_LOOKBACK)
        .mean()
    )

    data["REL_VOLUME"] = (
        data["Volume"] /
        data["AVG_VOLUME"].replace(0, np.nan)
    )

    return data


# ==========================================
# SIGNAL ENGINE
# ==========================================

def scan_reversal(df):

    data = calculate_indicators(df)

    if data.empty or len(data) < 30:
        return None

    current = data.iloc[-1]
    previous = data.iloc[-2]

    required_values = [
        current["Close"],
        current["EMA9"],
        current["EMA21"],
        current["VWAP"],
        current["RSI"],
        current["REL_VOLUME"],
        previous["EMA9"],
        previous["EMA21"]
    ]

    if not np.isfinite(required_values).all():
        return None

    # EMA CROSSOVER
    bullish_cross = (
        previous["EMA9"] <= previous["EMA21"]
        and current["EMA9"] > current["EMA21"]
    )

    bearish_cross = (
        previous["EMA9"] >= previous["EMA21"]
        and current["EMA9"] < current["EMA21"]
    )

    # VWAP
    bullish_vwap = (
        current["Close"] > current["VWAP"]
    )

    bearish_vwap = (
        current["Close"] < current["VWAP"]
    )

    # RSI
    bullish_rsi = current["RSI"] > 50
    bearish_rsi = current["RSI"] < 50

    # VOLUME
    volume_confirm = (
        current["REL_VOLUME"] >= VOLUME_MULTIPLIER
    )

    # BUY CONDITIONS
    buy_conditions = [
        bullish_cross,
        bullish_vwap,
        bullish_rsi,
        volume_confirm
    ]

    # SELL CONDITIONS
    sell_conditions = [
        bearish_cross,
        bearish_vwap,
        bearish_rsi,
        volume_confirm
    ]

    signal = "WAIT"

    if all(buy_conditions):
        signal = "BUY"

    elif all(sell_conditions):
        signal = "SELL"

    return {

        "Price": round(float(current["Close"]), 2),

        "EMA9": round(float(current["EMA9"]), 2),

        "EMA21": round(float(current["EMA21"]), 2),

        "VWAP": round(float(current["VWAP"]), 2),

        "RSI": round(float(current["RSI"]), 2),

        "Rel_Volume": round(
            float(current["REL_VOLUME"]), 2
        ),

        "EMA_Cross": (
            "BULLISH" if bullish_cross
            else "BEARISH" if bearish_cross
            else "NONE"
        ),

        "VWAP_Status": (
            "ABOVE" if bullish_vwap
            else "BELOW" if bearish_vwap
            else "AT VWAP"
        ),

        "Volume_Confirm": volume_confirm,

        "Bullish_Score": sum(buy_conditions),

        "Bearish_Score": sum(sell_conditions),

        "Signal": signal
    }
    
