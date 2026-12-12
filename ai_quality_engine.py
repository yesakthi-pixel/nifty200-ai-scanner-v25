
import numpy as np
import pandas as pd

# ==========================================
# NIFTY 200 AI QUALITY ENGINE V2.7
# 3M + 5M MULTI-TIMEFRAME CONFIRMATION
# ==========================================

REQUIRED = ["Open", "High", "Low", "Close", "Volume"]


def prepare_data(df):

    if df is None or df.empty:
        raise ValueError("NO DATA")

    data = df.copy()

    rename = {
        str(c).strip().lower(): c for c in data.columns
    }

    for col in REQUIRED:
        if col.lower() not in rename:
            raise ValueError(f"Missing column: {col}")

    data = data.rename(columns={
        rename[c.lower()]: c for c in REQUIRED
    })

    data = data[REQUIRED].copy()

    for col in REQUIRED:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    data = data.dropna(
        subset=["Open", "High", "Low", "Close"]
    )

    data = data[
        (data["Close"] > 0) &
        (data["High"] >= data["Low"])
    ]

    data["Volume"] = data["Volume"].fillna(0).clip(lower=0)

    if len(data) < 50:
        raise ValueError("Need 50 completed candles")

    return data


def calculate_indicators(df):

    data = prepare_data(df)

    data["EMA9"] = data["Close"].ewm(
        span=9, adjust=False
    ).mean()

    data["EMA21"] = data["Close"].ewm(
        span=21, adjust=False
    ).mean()

    delta = data["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, min_periods=14, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, min_periods=14, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    data["RSI"] = 100 - (100 / (1 + rs))

    previous_close = data["Close"].shift(1)

    tr = pd.concat([
        data["High"] - data["Low"],
        (data["High"] - previous_close).abs(),
        (data["Low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    data["ATR"] = tr.ewm(
        alpha=1/14, min_periods=14, adjust=False
    ).mean()

    typical = (
        data["High"] + data["Low"] + data["Close"]
    ) / 3

    if isinstance(data.index, pd.DatetimeIndex):

        dates = pd.Series(data.index.date, index=data.index)

        pv = typical * data["Volume"]

        data["VWAP"] = (
            pv.groupby(dates).cumsum() /
            data["Volume"].groupby(dates).cumsum().replace(0, np.nan)
        )

    else:

        data["VWAP"] = (
            (typical * data["Volume"]).cumsum() /
            data["Volume"].cumsum().replace(0, np.nan)
        )

    avg_volume = data["Volume"].rolling(
        20, min_periods=20
    ).mean()

    data["REL_VOLUME"] = (
        data["Volume"] / avg_volume.replace(0, np.nan)
    )

    return data


def detect_fvg(data):

    last = data.iloc[-1]

    for i in range(len(data)-1, 1, -1):

        first = data.iloc[i-2]
        third = data.iloc[i]

        if (
            third["Low"] > first["High"]
            and last["Low"] <= third["Low"]
            and last["Close"] >= first["High"]
        ):
            return "BULLISH"

        if (
            third["High"] < first["Low"]
            and last["High"] >= third["High"]
            and last["Close"] <= first["Low"]
        ):
            return "BEARISH"

    return "NONE"


def detect_breakout_retest(data, direction):

    if len(data) < 30:
        return False

    level_data = data.iloc[-26:-6]
    recent = data.iloc[-6:]

    if direction == "BULLISH":

        level = level_data["High"].max()

        breakout = (
            recent["Close"] > level
        ).any()

        retest = (
            recent["Low"].min() <= level * 1.0025
        )

        holding = (
            recent.iloc[-1]["Close"] >= level
        )

    else:

        level = level_data["Low"].min()

        breakout = (
            recent["Close"] < level
        ).any()

        retest = (
            recent["High"].max() >= level * 0.9975
        )

        holding = (
            recent.iloc[-1]["Close"] <= level
        )

    return bool(breakout and retest and holding)


def evaluate_timeframe(data, direction):

    last = data.iloc[-1]

    if not np.isfinite([
        last["RSI"],
        last["EMA9"],
        last["EMA21"],
        last["VWAP"],
        last["REL_VOLUME"],
        last["ATR"]
    ]).all():

        raise ValueError("Missing indicator data")

    bullish = direction == "BULLISH"

    checks = {}

    checks["EMA"] = (
        last["EMA9"] > last["EMA21"]
        if bullish else
        last["EMA9"] < last["EMA21"]
    )

    checks["VWAP"] = (
        last["Close"] > last["VWAP"]
        if bullish else
        last["Close"] < last["VWAP"]
    )

    checks["RSI"] = (
        40 <= last["RSI"] <= 70
        if bullish else
        30 <= last["RSI"] <= 60
    )

    checks["VOLUME"] = last["REL_VOLUME"] >= 1.5

    checks["BREAKOUT_RETEST"] = detect_breakout_retest(
        data, direction
    )

    fvg = detect_fvg(data)

    checks["FVG"] = fvg == direction

    weights = {
        "EMA": 20,
        "VWAP": 15,
        "RSI": 10,
        "VOLUME": 15,
        "BREAKOUT_RETEST": 25,
        "FVG": 15
    }

    score = sum(
        weights[key]
        for key, passed in checks.items()
        if passed
    )

    return {
        "score": score,
        "checks": checks,
        "fvg": fvg,
        "rsi": round(float(last["RSI"]), 2),
        "rel_volume": round(float(last["REL_VOLUME"]), 2),
        "close": float(last["Close"]),
        "ema9": round(float(last["EMA9"]), 2),
        "ema21": round(float(last["EMA21"]), 2),
        "vwap": round(float(last["VWAP"]), 2),
        "atr": float(last["ATR"])
    }


def trade_levels(data, direction):

    last = data.iloc[-1]

    entry = float(last["Close"])
    atr = float(last["ATR"])

    if direction == "BULLISH":

        swing = float(data.tail(7)["Low"].min())

        sl = min(swing, entry - atr)

        risk = max(entry - sl, entry * 0.002)

        sl = entry - risk

        return {
            "entry": round(entry, 2),
            "stop_loss": round(sl, 2),
            "target_1": round(entry + 2*risk, 2),
            "target_2": round(entry + 3*risk, 2),
            "risk_reward": "1:2 / 1:3"
        }

    swing = float(data.tail(7)["High"].max())

    sl = max(swing, entry + atr)

    risk = max(sl - entry, entry * 0.002)

    sl = entry + risk

    return {
        "entry": round(entry, 2),
        "stop_loss": round(sl, 2),
        "target_1": round(entry - 2*risk, 2),
        "target_2": round(entry - 3*risk, 2),
        "risk_reward": "1:2 / 1:3"
    }


def confirm_signal(df3, df5):

    try:

        d3 = calculate_indicators(df3)
        d5 = calculate_indicators(df5)

        results = {}

        for direction in ["BULLISH", "BEARISH"]:

            results[direction] = {
                "3M": evaluate_timeframe(d3, direction),
                "5M": evaluate_timeframe(d5, direction)
            }

        bull3 = results["BULLISH"]["3M"]["score"]
        bull5 = results["BULLISH"]["5M"]["score"]

        bear3 = results["BEARISH"]["3M"]["score"]
        bear5 = results["BEARISH"]["5M"]["score"]

        signal = "WAIT"
        strength = "NO TRADE"
        direction = "NEUTRAL"

        if bull3 >= 65 and bull5 >= 60:

            direction = "BULLISH"

            confidence = round((bull3 + bull5) / 2)

            if (
                bull3 >= 80 and bull5 >= 80
                and results["BULLISH"]["3M"]["rel_volume"] >= 1.5
                and results["BULLISH"]["5M"]["rel_volume"] >= 1.5
            ):
                signal = "BUY"
                strength = "STRONG BUY"
            else:
                signal = "BUY"
                strength = "BUY"

        elif bear3 >= 65 and bear5 >= 60:

            direction = "BEARISH"

            confidence = round((bear3 + bear5) / 2)

            if (
                bear3 >= 80 and bear5 >= 80
                and results["BEARISH"]["3M"]["rel_volume"] >= 1.5
                and results["BEARISH"]["5M"]["rel_volume"] >= 1.5
            ):
                signal = "SELL"
                strength = "STRONG SELL"
            else:
                signal = "SELL"
                strength = "SELL"

        else:

            confidence = max(
                bull3, bull5, bear3, bear5
            )

        output = {
            "signal": signal,
            "strength": strength,
            "direction": direction,
            "confidence": confidence,
            "bullish_3m_score": bull3,
            "bullish_5m_score": bull5,
            "bearish_3m_score": bear3,
            "bearish_5m_score": bear5,
            "data_status": "OK",
            "reason": "V2.7 Multi-Timeframe Quality Check"
        }

        if signal in ["BUY", "SELL"]:

            selected = (
                d5 if signal == "BUY" or signal == "SELL" else d5
            )

            output.update(
                trade_levels(selected, direction)
            )

        return output

    except Exception as exc:

        return {
            "signal": "WAIT",
            "strength": "NO TRADE",
            "direction": "NEUTRAL",
            "confidence": 0,
            "data_status": "INVALID",
            "reason": str(exc)
        }
