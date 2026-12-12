
import time
from datetime import datetime, time as dt_time
from zoneinfo import ZoneInfo
from io import StringIO

import pandas as pd
import requests
import yfinance as yf


# ==========================================
# V2.8 FREE TOP 200 VOLUME ENGINE
# NSE EQ + YAHOO FINANCE
# ==========================================

NSE_URL = (
    "https://nsearchives.nseindia.com/"
    "content/equities/EQUITY_L.csv"
)

TOP_N = 200
BATCH_SIZE = 20


# ==========================================
# 1. NSE EQUITY UNIVERSE
# ==========================================

def load_nse_equity_universe():

    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "text/csv,*/*",
        "Referer": "https://www.nseindia.com/"
    }

    session = requests.Session()

    session.headers.update(headers)

    session.get(
        "https://www.nseindia.com/",
        timeout=20
    )

    response = session.get(
        NSE_URL,
        timeout=30
    )

    response.raise_for_status()

    df = pd.read_csv(StringIO(response.text))

    df.columns = [
        str(c).strip().upper()
        for c in df.columns
    ]

    if not {"SYMBOL", "SERIES"}.issubset(df.columns):
        raise ValueError("Invalid NSE Equity Master")

    df["SYMBOL"] = (
        df["SYMBOL"].astype(str).str.strip()
    )

    df["SERIES"] = (
        df["SERIES"].astype(str).str.strip().str.upper()
    )

    df = df[
        (df["SERIES"] == "EQ") &
        (df["SYMBOL"] != "") &
        (df["SYMBOL"].str.upper() != "NAN")
    ]

    return (
        df.drop_duplicates("SYMBOL")
        .sort_values("SYMBOL")
        .reset_index(drop=True)
    )


# ==========================================
# 2. SELECT COMPLETE TRADING DATE
# ==========================================

def get_completed_session_date(all_dates):

    dates = sorted(set(all_dates))

    if not dates:
        raise ValueError("No trading dates received")

    now = datetime.now(
        ZoneInfo("Asia/Kolkata")
    )

    market_open = dt_time(9, 15)
    market_close = dt_time(15, 30)

    market_in_progress = (
        now.weekday() < 5 and
        market_open <= now.time() < market_close
    )

    if market_in_progress:

        previous_dates = [
            d for d in dates
            if d < now.date()
        ]

        if not previous_dates:
            raise ValueError(
                "Previous completed session unavailable"
            )

        return previous_dates[-1]

    return dates[-1]


# ==========================================
# 3. YAHOO BATCH DOWNLOAD
# ==========================================

def download_volume_batch(tickers):

    raw = yf.download(
        tickers=tickers,
        period="5d",
        interval="5m",
        group_by="ticker",
        auto_adjust=False,
        progress=False,
        threads=True,
        prepost=False,
        timeout=30
    )

    if raw is None or raw.empty:
        return {}

    output = {}

    for ticker in tickers:

        try:

            if isinstance(raw.columns, pd.MultiIndex):

                if ticker not in raw.columns.get_level_values(0):
                    continue

                data = raw[ticker].copy()

            else:

                if len(tickers) != 1:
                    continue

                data = raw.copy()

            if "Volume" not in data.columns:
                continue

            volume = pd.to_numeric(
                data["Volume"],
                errors="coerce"
            ).dropna()

            if volume.empty:
                continue

            volume = volume[volume >= 0]

            if volume.empty:
                continue

            daily = volume.groupby(
                volume.index.date
            ).sum()

            output[ticker] = daily

        except Exception:
            continue

    return output


# ==========================================
# 4. TOP 200 RANKING
# ==========================================

def get_top_200_volume_stocks(
    progress_callback=None
):

    universe = load_nse_equity_universe()

    symbols = universe["SYMBOL"].tolist()

    tickers = [
        symbol + ".NS"
        for symbol in symbols
    ]

    all_volume = {}

    batches = [
        tickers[i:i + BATCH_SIZE]
        for i in range(0, len(tickers), BATCH_SIZE)
    ]

    for number, batch in enumerate(
        batches, start=1
    ):

        try:

            result = download_volume_batch(batch)

            all_volume.update(result)

        except Exception:
            pass

        if progress_callback:

            progress_callback(
                number / len(batches)
            )

        time.sleep(1)

    if not all_volume:

        raise ValueError(
            "Yahoo Finance volume download failed"
        )

    all_dates = []

    for daily in all_volume.values():
        all_dates.extend(list(daily.index))

    session_date = get_completed_session_date(
        all_dates
    )

    rows = []
    missing = []

    for ticker in tickers:

        daily = all_volume.get(ticker)

        if daily is None or session_date not in daily.index:

            missing.append(
                ticker.replace(".NS", "")
            )

            continue

        volume = int(daily.loc[session_date])

        if volume <= 0:

            missing.append(
                ticker.replace(".NS", "")
            )

            continue

        rows.append({
            "Stock": ticker.replace(".NS", ""),
            "Yahoo Symbol": ticker,
            "Volume": volume,
            "Volume Date": str(session_date)
        })

    volume_df = pd.DataFrame(rows)

    if len(volume_df) < TOP_N:

        raise ValueError(
            f"Only {len(volume_df)} stocks have valid "
            f"volume for {session_date}. "
            "Cannot verify a complete Top 200."
        )

    volume_df = volume_df.sort_values(
        "Volume",
        ascending=False
    ).head(TOP_N).reset_index(drop=True)

    volume_df.insert(
        0,
        "Rank",
        range(1, TOP_N + 1)
    )

    missing_df = pd.DataFrame({
        "Stock": missing
    })

    return volume_df, missing_df


# ==========================================
# 5. SUMMARY
# ==========================================

def get_universe_summary(top_df, missing_df):

    return {
        "Top Stocks": len(top_df),
        "Volume Date": top_df["Volume Date"].iloc[0],
        "Highest Volume Stock": top_df.iloc[0]["Stock"],
        "Highest Volume": int(top_df.iloc[0]["Volume"]),
        "Missing Stocks": len(missing_df)
          }
          
