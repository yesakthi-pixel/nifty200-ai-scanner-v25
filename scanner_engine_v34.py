
import pandas as pd
import numpy as np
import yfinance as yf

from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

INTERVAL_MINUTES = 5


# ==========================================
# MARKET STATUS
# ==========================================

def market_is_open(now=None):

    now = now or datetime.now(IST)

    return (
        now.weekday() < 5
        and time(9, 15) <= now.time() < time(15, 30)
    )


# ==========================================
# TIMEZONE CONVERSION
# ==========================================

def to_ist_timestamp(value):

    ts = pd.Timestamp(value)

    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")

    return ts.tz_convert(IST).to_pydatetime()


# ==========================================
# DATA FRESHNESS ENGINE V34
# ==========================================

def classify_freshness(
    last_candle,
    fetched_at,
    now=None
):

    now = now or datetime.now(IST)

    if not market_is_open(now):
        return "MARKET CLOSED", None

    if last_candle is None or pd.isna(last_candle):
        return "STALE", None

    # Yahoo timestamp is candle START time.
    # Calculate actual candle completion time.
    candle_close_time = (
        last_candle + timedelta(
            minutes=INTERVAL_MINUTES
        )
    )

    age = (
        now - candle_close_time
    ).total_seconds() / 60

    if age < -0.5:
        return "STALE", None

    age = max(0.0, age)

    # Check when Yahoo data was fetched
    if fetched_at is None:
        return "STALE", round(age, 1)

    fetch_age = (
        now - fetched_at
    ).total_seconds() / 60

    if fetch_age < -0.5 or fetch_age > 10:
        return "STALE", round(age, 1)

    if age <= 10:
        return "FRESH", round(age, 1)

    elif age <= 30:
        return "DELAYED", round(age, 1)

    return "STALE", round(age, 1)


# ==========================================
# RSI
# ==========================================

def calculate_rsi(series, period=14):

    delta = series.diff()

    gain = delta.clip(
        lower=0
    ).ewm(
        alpha=1 / period,
        adjust=False
    ).mean()

    loss = (-delta.clip(
        upper=0
    )).ewm(
        alpha=1 / period,
        adjust=False
    ).mean()

    rs = gain / loss.replace(0, np.nan)

    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask(
        (loss == 0) & (gain > 0),
        100
    )

    rsi = rsi.mask(
        (gain == 0) & (loss > 0),
        0
    )

    rsi = rsi.mask(
        (gain == 0) & (loss == 0),
        50
    )

    return rsi


# ==========================================
# EMPTY RESULT
# ==========================================

def empty_result(symbol, reason):

    return {
        "Stock": symbol,
        "Signal": "WAIT",
        "Original Signal": "WAIT",
        "Data Status": "STALE",
        "Data Age (Min)": None,
        "Last Candle Time": None,
        "Data Fetched At": None,
        "Reason": reason
    }


# ==========================================
# MAIN SCANNER V34
# ==========================================

def scan_stock(symbol):

    ticker = (
        symbol
        if symbol.endswith(".NS")
        else f"{symbol}.NS"
    )

    fetched_at = datetime.now(IST)

    try:

        df = yf.download(
            ticker,
            period="5d",
            interval="5m",
            auto_adjust=False,
            progress=False,
            threads=False
        )

        fetch_completed_at = datetime.now(IST)

        if df is None or df.empty:
            return empty_result(
                symbol,
                "No Yahoo Finance data"
            )

        # Handle Yahoo MultiIndex
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        required = {
            "Open",
            "High",
            "Low",
            "Close",
            "Volume"
        }

        if not required.issubset(df.columns):

            return empty_result(
                symbol,
                "OHLCV columns missing"
            )

        df = df.dropna(
            subset=[
                "Open",
                "High",
                "Low",
                "Close",
                "Volume"
            ]
        ).copy()

        if len(df) < 25:

            return empty_result(
                symbol,
                "Insufficient candles"
            )

        # ==================================
        # TIMEZONE
        # ==================================

        idx = pd.DatetimeIndex(df.index)

        if idx.tz is None:
            idx = idx.tz_localize("UTC")

        df.index = idx.tz_convert(IST)

        now = datetime.now(IST)

        # ==================================
        # REMOVE INCOMPLETE CANDLES
        # ==================================

        candle_close_times = (
            df.index
            + pd.Timedelta(minutes=INTERVAL_MINUTES)
        )

        completed = (
            candle_close_times
            <= pd.Timestamp(now)
        )

        df = df.loc[completed].copy()

        if len(df) < 25:

            return empty_result(
                symbol,
                "Not enough completed candles"
            )

        # ==================================
        # INDICATORS
        # ==================================

        df["EMA9"] = df["Close"].ewm(
            span=9,
            adjust=False
        ).mean()

        df["EMA21"] = df["Close"].ewm(
            span=21,
            adjust=False
        ).mean()

        df["RSI"] = calculate_rsi(
            df["Close"]
        )

        # ==================================
        # DAILY VWAP
        # ==================================

        typical = (
            df["High"]
            + df["Low"]
            + df["Close"]
        ) / 3

        dates = pd.Series(
            df.index.date,
            index=df.index
        )

        pv = typical * df["Volume"]

        cumulative_pv = (
            pv.groupby(dates).cumsum()
        )

        cumulative_volume = (
            df["Volume"]
            .groupby(dates)
            .cumsum()
            .replace(0, np.nan)
        )

        df["VWAP"] = (
            cumulative_pv / cumulative_volume
        )

        # ==================================
        # RELATIVE VOLUME
        # ==================================

        df["VolAvg20"] = (
            df["Volume"]
            .rolling(20)
            .mean()
        )

        df["Relative Volume"] = (
            df["Volume"]
            / df["VolAvg20"].replace(0, np.nan)
        )

        # ==================================
        # LATEST COMPLETED CANDLE
        # ==================================

        last = df.iloc[-1]

        price = float(last["Close"])
        ema9 = float(last["EMA9"])
        ema21 = float(last["EMA21"])

        vwap = (
            float(last["VWAP"])
            if pd.notna(last["VWAP"])
            else np.nan
        )

        rsi = (
            float(last["RSI"])
            if pd.notna(last["RSI"])
            else np.nan
        )

        relvol = (
            float(last["Relative Volume"])
            if pd.notna(last["Relative Volume"])
            else 0.0
        )

        if not np.isfinite(price):
            return empty_result(
                symbol,
                "Invalid latest price"
            )

        # ==================================
        # EMA STATUS
        # ==================================

        if ema9 > ema21:
            ema_cross = "BULLISH"

        elif ema9 < ema21:
            ema_cross = "BEARISH"

        else:
            ema_cross = "NONE"

        # ==================================
        # VWAP STATUS
        # ==================================

        if np.isfinite(vwap):

            vwap_status = (
                "ABOVE" if price > vwap
                else "BELOW"
            )

        else:
            vwap_status = "UNKNOWN"

        # ==================================
        # VOLUME CONFIRMATION
        # ==================================

        volume_confirm = relvol >= 1.5

        # ==================================
        # BUY / SELL SCORE
        # ==================================

        buy_score = sum([
            ema9 > ema21,
            price > vwap if np.isfinite(vwap) else False,
            rsi >= 55 if np.isfinite(rsi) else False,
            volume_confirm
        ])

        sell_score = sum([
            ema9 < ema21,
            price < vwap if np.isfinite(vwap) else False,
            rsi <= 45 if np.isfinite(rsi) else False,
            volume_confirm
        ])

        # ==================================
        # ORIGINAL SIGNAL
        # ==================================

        if (
            buy_score >= 3
            and buy_score > sell_score
        ):
            original_signal = "BUY"

        elif (
            sell_score >= 3
            and sell_score > buy_score
        ):
            original_signal = "SELL"

        else:
            original_signal = "WAIT"

        # ==================================
        # DATA FRESHNESS
        # ==================================

        last_candle = to_ist_timestamp(
            df.index[-1]
        )

        data_status, data_age = classify_freshness(
            last_candle,
            fetch_completed_at
        )

        # ==================================
        # FINAL SIGNAL GATE
        # ==================================

        if data_status == "FRESH":

            final_signal = original_signal
            reason = ""

        else:

            final_signal = "WAIT"

            reason = (
                f"{data_status}: "
                "Trade signal blocked"
            )

        # ==================================
        # RESULT
        # ==================================

        return {

            "Stock": symbol,

            "Signal": final_signal,

            "Original Signal": original_signal,

            "Price": round(price, 2),

            "EMA9": round(ema9, 2),

            "EMA21": round(ema21, 2),

            "EMA Cross": ema_cross,

            "VWAP": (
                round(vwap, 2)
                if np.isfinite(vwap)
                else np.nan
            ),

            "VWAP Status": vwap_status,

            "RSI": (
                round(rsi, 2)
                if np.isfinite(rsi)
                else np.nan
            ),

            "Relative Volume": round(relvol, 2),

            "Volume Confirm": bool(volume_confirm),

            "BUY Score": int(buy_score),

            "SELL Score": int(sell_score),

            "Last Candle Time": last_candle.strftime(
                "%d-%m-%Y %H:%M:%S"
            ),

            "Candle Close Time": (
                last_candle
                + timedelta(minutes=INTERVAL_MINUTES)
            ).strftime("%d-%m-%Y %H:%M:%S"),

            "Data Fetched At": fetch_completed_at.strftime(
                "%d-%m-%Y %H:%M:%S"
            ),

            "Data Age (Min)": data_age,

            "Data Status": data_status,

            "Reason": reason
        }

    except Exception as exc:

        return empty_result(
            symbol,
            str(exc)[:180]
      )
      
