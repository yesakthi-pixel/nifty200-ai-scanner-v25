import yfinance as yf
import pandas as pd
import numpy as np

from datetime import datetime, time
from zoneinfo import ZoneInfo


# ==========================================
# NIFTY 200 AI SCANNER V3.5
# 4 CONDITION MATCH TRACKER
# 5 MINUTE | BUY + SELL
# ==========================================

IST = ZoneInfo("Asia/Kolkata")

INTERVAL = "5m"
PERIOD = "5d"

RSI_BUY_LEVEL = 60
RSI_SELL_LEVEL = 40
RVOL_LEVEL = 1.5

EMA_FAST = 9
EMA_SLOW = 21
RVOL_PERIOD = 20


# ==========================================
# TIME FUNCTIONS
# ==========================================

def get_ist_now():
    return datetime.now(IST)


def market_is_open(now=None):

    if now is None:
        now = get_ist_now()

    if now.weekday() >= 5:
        return False

    current_time = now.time()

    return time(9, 15) <= current_time < time(15, 30)


def format_time(value):

    if value is None or pd.isna(value):
        return "N/A"

    return value.strftime("%d-%m-%Y %I:%M:%S %p")


# ==========================================
# DATA DOWNLOAD
# ==========================================

def download_stock_data(symbol):

    ticker = symbol

    if not ticker.endswith(".NS"):
        ticker = ticker + ".NS"

    df = yf.download(
        ticker,
        period=PERIOD,
        interval=INTERVAL,
        progress=False,
        auto_adjust=False,
        threads=False
    )

    if df is None or df.empty:
        return None

    # Handle Yahoo Finance MultiIndex columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required = ["Open", "High", "Low", "Close", "Volume"]

    for column in required:
        if column not in df.columns:
            return None

    df = df[required].copy()

    # Convert index to IST
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")

    df.index = df.index.tz_convert("Asia/Kolkata")

    # Remove incomplete candles
    now = get_ist_now()

    candle_close_times = df.index + pd.Timedelta(minutes=5)

    df = df.loc[candle_close_times <= pd.Timestamp(now)].copy()

    if len(df) < 30:
        return None

    return df


# ==========================================
# RSI CALCULATION
# ==========================================

def calculate_rsi(series, period=14):

    delta = series.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask(
        (avg_loss == 0) & (avg_gain > 0),
        100
    )

    rsi = rsi.mask(
        (avg_gain == 0) & (avg_loss > 0),
        0
    )

    return rsi


# ==========================================
# INDICATOR CALCULATION
# ==========================================

def calculate_indicators(df):

    df = df.copy()

    df["EMA9"] = df["Close"].ewm(
        span=EMA_FAST,
        adjust=False
    ).mean()

    df["EMA21"] = df["Close"].ewm(
        span=EMA_SLOW,
        adjust=False
    ).mean()

    df["RSI"] = calculate_rsi(df["Close"])

    # Daily VWAP
    typical_price = (
        df["High"] + df["Low"] + df["Close"]
    ) / 3

    df["TPV"] = typical_price * df["Volume"]

    df["TradingDate"] = df.index.date

    df["Cumulative_TPV"] = (
        df.groupby("TradingDate")["TPV"].cumsum()
    )

    df["Cumulative_Volume"] = (
        df.groupby("TradingDate")["Volume"].cumsum()
    )

    df["VWAP"] = (
        df["Cumulative_TPV"] /
        df["Cumulative_Volume"].replace(0, np.nan)
    )

    # Relative Volume
    # Current candle volume compared with previous 20 candles average
    df["AverageVolume"] = (
        df["Volume"]
        .shift(1)
        .rolling(RVOL_PERIOD)
        .mean()
    )

    df["RVOL"] = (
        df["Volume"] /
        df["AverageVolume"].replace(0, np.nan)
    )

    return df


# ==========================================
# 4 CONDITION MATCH TRACKER
# ==========================================

def add_condition_columns(df):

    df = df.copy()

    # BUY CONDITIONS
    df["BUY_EMA"] = df["EMA9"] > df["EMA21"]

    df["BUY_VWAP"] = df["Close"] > df["VWAP"]

    df["BUY_RSI"] = df["RSI"] > RSI_BUY_LEVEL

    df["BUY_RVOL"] = df["RVOL"] > RVOL_LEVEL

    # SELL CONDITIONS
    df["SELL_EMA"] = df["EMA9"] < df["EMA21"]

    df["SELL_VWAP"] = df["Close"] < df["VWAP"]

    df["SELL_RSI"] = df["RSI"] < RSI_SELL_LEVEL

    df["SELL_RVOL"] = df["RVOL"] > RVOL_LEVEL

    buy_columns = [
        "BUY_EMA",
        "BUY_VWAP",
        "BUY_RSI",
        "BUY_RVOL"
    ]

    sell_columns = [
        "SELL_EMA",
        "SELL_VWAP",
        "SELL_RSI",
        "SELL_RVOL"
    ]

    df["BUY_MATCH_COUNT"] = df[buy_columns].sum(axis=1)

    df["SELL_MATCH_COUNT"] = df[sell_columns].sum(axis=1)

    # All four conditions must match on the same candle
    df["BUY_ALL_MATCH"] = df[buy_columns].all(axis=1)

    df["SELL_ALL_MATCH"] = df[sell_columns].all(axis=1)

    return df


# ==========================================
# INDIVIDUAL CONDITION MATCH DETAILS
# ==========================================

def get_last_condition_match(df, column):

    matched = df[df[column] == True]

    if matched.empty:
        return {
            "time": "Not Matched",
            "price": None
        }

    row = matched.iloc[-1]

    return {
        "time": format_time(matched.index[-1]),
        "price": round(float(row["Close"]), 2)
    }


# ==========================================
# ALL FOUR CONDITIONS MATCH DETAILS
# ==========================================

def get_last_full_match(df, column):

    matched = df[df[column] == True]

    if matched.empty:
        return {
            "time": "Not Matched",
            "price": None,
            "rsi": None,
            "rvol": None
        }

    row = matched.iloc[-1]

    return {
        "time": format_time(matched.index[-1]),
        "price": round(float(row["Close"]), 2),
        "rsi": round(float(row["RSI"]), 2),
        "rvol": round(float(row["RVOL"]), 2)
    }


# ==========================================
# MAIN STOCK SCANNER
# ==========================================

def scan_stock(symbol):

    fetched_at = get_ist_now()

    try:

        df = download_stock_data(symbol)

        if df is None or df.empty:
            return {
                "Stock": symbol,
                "Signal": "WAIT",
                "Data Status": "NO DATA",
                "Error": "Yahoo Finance data unavailable"
            }

        df = calculate_indicators(df)

        df = add_condition_columns(df)

        df = df.dropna(
            subset=[
                "EMA9",
                "EMA21",
                "RSI",
                "VWAP",
                "RVOL"
            ]
        )

        if df.empty:
            return {
                "Stock": symbol,
                "Signal": "WAIT",
                "Data Status": "INSUFFICIENT DATA",
                "Error": "Indicator calculation incomplete"
            }

        # Latest completed candle
        latest = df.iloc[-1]

        last_candle_time = df.index[-1]

        candle_close_time = (
            last_candle_time + pd.Timedelta(minutes=5)
        )

        now = get_ist_now()

        data_age = (
            pd.Timestamp(now) - candle_close_time
        ).total_seconds() / 60

        # ==================================
        # DATA FRESHNESS
        # ==================================

        if not market_is_open(now):

            data_status = "MARKET CLOSED"

        elif data_age <= 10:

            data_status = "FRESH"

        elif data_age <= 30:

            data_status = "DELAYED"

        else:

            data_status = "STALE"

        # ==================================
        # INDIVIDUAL BUY MATCHES
        # ==================================

        buy_ema = get_last_condition_match(
            df, "BUY_EMA"
        )

        buy_vwap = get_last_condition_match(
            df, "BUY_VWAP"
        )

        buy_rsi = get_last_condition_match(
            df, "BUY_RSI"
        )

        buy_rvol = get_last_condition_match(
            df, "BUY_RVOL"
        )

        # ==================================
        # INDIVIDUAL SELL MATCHES
        # ==================================

        sell_ema = get_last_condition_match(
            df, "SELL_EMA"
        )

        sell_vwap = get_last_condition_match(
            df, "SELL_VWAP"
        )

        sell_rsi = get_last_condition_match(
            df, "SELL_RSI"
        )

        sell_rvol = get_last_condition_match(
            df, "SELL_RVOL"
        )

        # ==================================
        # FULL MATCH HISTORY
        # ==================================

        buy_full = get_last_full_match(
            df, "BUY_ALL_MATCH"
        )

        sell_full = get_last_full_match(
            df, "SELL_ALL_MATCH"
        )

        # ==================================
        # FINAL SIGNAL
        # ==================================

        signal = "WAIT"
        entry_price = None
        signal_time = "N/A"

        if data_status == "FRESH":

            if bool(latest["BUY_ALL_MATCH"]):

                signal = "BUY"

                entry_price = round(
                    float(latest["Close"]), 2
                )

                signal_time = format_time(last_candle_time)

            elif bool(latest["SELL_ALL_MATCH"]):

                signal = "SELL"

                entry_price = round(
                    float(latest["Close"]), 2
                )

                signal_time = format_time(last_candle_time)

        # ==================================
        # OUTPUT
        # ==================================

        result = {

            "Stock": symbol,

            "Signal": signal,

            "Entry Price": entry_price,

            "Signal Time": signal_time,

            "Current Price": round(
                float(latest["Close"]), 2
            ),

            "EMA9": round(float(latest["EMA9"]), 2),

            "EMA21": round(float(latest["EMA21"]), 2),

            "VWAP": round(float(latest["VWAP"]), 2),

            "RSI": round(float(latest["RSI"]), 2),

            "RVOL": round(float(latest["RVOL"]), 2),

            # BUY CONDITION MATCH DETAILS
            "BUY EMA Match Time": buy_ema["time"],
            "BUY EMA Match Price": buy_ema["price"],

            "BUY VWAP Match Time": buy_vwap["time"],
            "BUY VWAP Match Price": buy_vwap["price"],

            "BUY RSI Match Time": buy_rsi["time"],
            "BUY RSI Match Price": buy_rsi["price"],

            "BUY RVOL Match Time": buy_rvol["time"],
            "BUY RVOL Match Price": buy_rvol["price"],

            # SELL CONDITION MATCH DETAILS
            "SELL EMA Match Time": sell_ema["time"],
            "SELL EMA Match Price": sell_ema["price"],

            "SELL VWAP Match Time": sell_vwap["time"],
            "SELL VWAP Match Price": sell_vwap["price"],

            "SELL RSI Match Time": sell_rsi["time"],
            "SELL RSI Match Price": sell_rsi["price"],

            "SELL RVOL Match Time": sell_rvol["time"],
            "SELL RVOL Match Price": sell_rvol["price"],

            # ALL FOUR CONDITIONS MATCHED
            "BUY 4 Condition Match Time": buy_full["time"],
            "BUY 4 Condition Match Price": buy_full["price"],

            "SELL 4 Condition Match Time": sell_full["time"],
            "SELL 4 Condition Match Price": sell_full["price"],

            # CANDLE INFORMATION
            "Last Candle Time": format_time(last_candle_time),

            "Candle Close Time": format_time(candle_close_time),

            "Data Fetched At": format_time(fetched_at),

            "Data Age (Min)": round(data_age, 1),

            "Data Status": data_status,

            "Error": ""

        }

        return result

    except Exception as e:

        return {
            "Stock": symbol,
            "Signal": "WAIT",
            "Data Status": "ERROR",
            "Error": str(e)
  }
