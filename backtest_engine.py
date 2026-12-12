
import pandas as pd
import numpy as np


# ==========================================
# V2.9 BACKTEST ENGINE
# Based on V2.6 scan_reversal logic
# ==========================================

def calculate_indicators(df):

    data = df.copy()

    data.columns = [str(c).title() for c in data.columns]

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

    typical = (data["High"] + data["Low"] + data["Close"]) / 3
    cumulative_volume = data["Volume"].cumsum()

    data["VWAP"] = (
        (typical * data["Volume"]).cumsum()
        / cumulative_volume.replace(0, np.nan)
    )

    data["AVG_VOLUME"] = data["Volume"].rolling(20).mean()
    data["REL_VOLUME"] = (
        data["Volume"] / data["AVG_VOLUME"].replace(0, np.nan)
    )

    return data


def detect_fvg(data):

    data = data.copy()
    data["BULLISH_FVG"] = False
    data["BEARISH_FVG"] = False

    for i in range(2, len(data)):

        if data["Low"].iloc[i] > data["High"].iloc[i-2]:
            data.iloc[
                i, data.columns.get_loc("BULLISH_FVG")
            ] = True

        if data["High"].iloc[i] < data["Low"].iloc[i-2]:
            data.iloc[
                i, data.columns.get_loc("BEARISH_FVG")
            ] = True

    return data


def get_signal(data, index):

    if index < 30:
        return None

    window = data.iloc[:index + 1]
    last = window.iloc[-1]

    resistance = window["High"].iloc[-21:-1].max()
    support = window["Low"].iloc[-21:-1].min()

    bullish_breakout = last["Close"] > resistance
    bearish_breakout = last["Close"] < support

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

    if bullish_score >= 4:
        return "BUY"

    if bearish_score >= 4:
        return "SELL"

    return None


def backtest_stock(
    df,
    stock="UNKNOWN",
    max_holding_candles=20
):

    data = calculate_indicators(df)

    if data.empty or len(data) < 50:
        return pd.DataFrame()

    data = detect_fvg(data)

    trades = []
    i = 30

    while i < len(data) - 1:

        signal = get_signal(data, i)

        if signal not in ["BUY", "SELL"]:
            i += 1
            continue

        signal_candle = data.iloc[i]
        entry_candle = data.iloc[i + 1]

        entry = float(entry_candle["Open"])

        if signal == "BUY":
            stop = float(signal_candle["Low"])
            risk = entry - stop
        else:
            stop = float(signal_candle["High"])
            risk = stop - entry

        if not np.isfinite(risk) or risk <= 0:
            i += 1
            continue

        target1 = (
            entry + risk if signal == "BUY"
            else entry - risk
        )

        target2 = (
            entry + 2 * risk if signal == "BUY"
            else entry - 2 * risk
        )

        exit_reason = "TIME EXIT"
        exit_price = None
        exit_index = min(
            i + max_holding_candles,
            len(data) - 1
        )

        target1_hit = False
        target2_hit = False

        for j in range(i + 1, exit_index + 1):

            candle = data.iloc[j]

            if signal == "BUY":

                sl_hit = candle["Low"] <= stop
                t1_hit = candle["High"] >= target1
                t2_hit = candle["High"] >= target2

            else:

                sl_hit = candle["High"] >= stop
                t1_hit = candle["Low"] <= target1
                t2_hit = candle["Low"] <= target2

            # Conservative rule: SL first if both hit
            if sl_hit:
                exit_reason = "STOP LOSS"
                exit_price = stop
                exit_index = j
                break

            if t2_hit:
                target1_hit = True
                target2_hit = True
                exit_reason = "TARGET 2"
                exit_price = target2
                exit_index = j
                break

            if t1_hit:
                target1_hit = True
                exit_reason = "TARGET 1"
                exit_price = target1
                exit_index = j
                break

        if exit_price is None:
            exit_price = float(data.iloc[exit_index]["Close"])

        pnl_points = (
            exit_price - entry
            if signal == "BUY"
            else entry - exit_price
        )

        r_multiple = pnl_points / risk

        trades.append({

            "Stock": stock,
            "Direction": signal,
            "Signal Time": data.index[i],
            "Entry Time": data.index[i + 1],
            "Exit Time": data.index[exit_index],
            "Entry": round(entry, 2),
            "Stop Loss": round(stop, 2),
            "Target 1": round(target1, 2),
            "Target 2": round(target2, 2),
            "Exit Price": round(exit_price, 2),
            "Exit Reason": exit_reason,
            "Target 1 Hit": target1_hit,
            "Target 2 Hit": target2_hit,
            "P&L Points": round(pnl_points, 2),
            "R Multiple": round(r_multiple, 2)

        })

        # Avoid overlapping trades
        i = exit_index + 1

    return pd.DataFrame(trades)


def calculate_backtest_metrics(trades):

    if trades.empty:
        return {
            "Total Trades": 0,
            "Win Rate %": 0,
            "Net R": 0,
            "Average R": 0,
            "Max Drawdown R": 0
        }

    pnl = trades["R Multiple"].astype(float)

    equity = pnl.cumsum()
    peak = equity.cummax()
    drawdown = equity - peak

    wins = int((pnl > 0).sum())

    return {

        "Total Trades": len(trades),

        "Wins": wins,

        "Losses": int((pnl < 0).sum()),

        "Win Rate %": round(
            wins / len(trades) * 100, 2
        ),

        "Net R": round(pnl.sum(), 2),

        "Average R": round(pnl.mean(), 2),

        "Max Drawdown R": round(
            abs(drawdown.min()), 2
        )

  }
  
