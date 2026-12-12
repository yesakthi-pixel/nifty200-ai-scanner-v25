
import streamlit as st
import pandas as pd
import yfinance as yf
import time

from concurrent.futures import ThreadPoolExecutor, as_completed

from universe_engine import get_top_200_volume_stocks
from ai_quality_engine import confirm_signal


# ==========================================
# NIFTY 200 AI SCANNER V2.8
# FREE NSE EQUITY TOP 200 VOLUME
# ==========================================

st.set_page_config(
    page_title="AI Scanner V2.8",
    page_icon="📈",
    layout="wide"
)

st.title("📈 NSE TOP 200 AI SCANNER V2.8")

st.caption(
    "FREE DATA | TOP 200 VOLUME QUANTITY | "
    "3M + 5M | AI QUALITY FILTER"
)

st.info(
    "Data: Yahoo Finance + NSE Equity Master. "
    "Latest available data; real-time feed is not guaranteed."
)


# ==========================================
# SETTINGS
# ==========================================

if "v28_top" not in st.session_state:
    st.session_state["v28_top"] = None

if "v28_results" not in st.session_state:
    st.session_state["v28_results"] = None


# ==========================================
# STOCK VOLUME RANKING
# ==========================================

st.subheader("1. NSE Overall Volume Ranking")

st.write(
    "All eligible NSE EQ stocks are ranked using "
    "the latest completed trading session's share volume."
)

if st.button(
    "🔄 LOAD TOP 200 VOLUME STOCKS",
    type="primary",
    use_container_width=True
):

    progress = st.progress(0)
    status = st.empty()

    try:

        def update_progress(value):
            progress.progress(min(value, 1.0))
            status.text(
                f"Loading NSE Volume Data: {value*100:.0f}%"
            )

        top_df, missing_df = get_top_200_volume_stocks(
            progress_callback=update_progress
        )

        if len(top_df) != 200:
            raise ValueError(
                "Verified Top 200 list unavailable"
            )

        st.session_state["v28_top"] = top_df
        st.session_state["v28_missing"] = missing_df

        st.session_state["v28_results"] = None

        progress.empty()
        status.empty()

        st.success(
            "Top 200 Volume Ranking completed!"
        )

    except Exception as exc:

        progress.empty()
        status.empty()

        st.error(
            f"Volume Ranking Error: {str(exc)}"
        )


# ==========================================
# DISPLAY TOP 200
# ==========================================

top_df = st.session_state["v28_top"]

if top_df is not None:

    st.divider()

    st.subheader("🏆 TOP 200 VOLUME STOCKS")

    a, b, c = st.columns(3)

    a.metric("Ranked Stocks", len(top_df))

    b.metric(
        "Highest Volume",
        f"{int(top_df['Volume'].iloc[0]):,}"
    )

    c.metric(
        "Volume Date",
        str(top_df["Volume Date"].iloc[0])
    )

    st.dataframe(
        top_df,
        use_container_width=True,
        hide_index=True
    )

    missing_df = st.session_state.get(
        "v28_missing",
        pd.DataFrame()
    )

    with st.expander("Volume Data Missing Stocks"):

        st.write(
            f"Stocks without usable volume: {len(missing_df)}"
        )

        st.dataframe(
            missing_df,
            use_container_width=True,
            hide_index=True
        )

    st.download_button(
        "📥 Download Top 200 Volume CSV",
        data=top_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="v28_top200_volume.csv",
        mime="text/csv",
        use_container_width=True
    )


# ==========================================
# CANDLE DATA PREPARATION
# ==========================================

REQUIRED = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume"
]


def normalize_data(raw):

    if raw is None or raw.empty:
        return pd.DataFrame()

    data = raw.copy()

    if isinstance(data.columns, pd.MultiIndex):

        found = False

        for level in range(data.columns.nlevels):

            values = set(
                data.columns.get_level_values(level)
            )

            if set(REQUIRED).issubset(values):

                data.columns = (
                    data.columns.get_level_values(level)
                )

                found = True
                break

        if not found:
            return pd.DataFrame()

    data = data.loc[
        :, ~data.columns.duplicated()
    ]

    if not set(REQUIRED).issubset(data.columns):
        return pd.DataFrame()

    data = data[REQUIRED].copy()

    for col in REQUIRED:

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    data = data.dropna(
        subset=REQUIRED
    )

    data = data[
        (data["Close"] > 0) &
        (data["High"] >= data["Low"]) &
        (data["Volume"] >= 0)
    ]

    if not isinstance(
        data.index,
        pd.DatetimeIndex
    ):
        return pd.DataFrame()

    return data.sort_index()


def make_timeframe(raw, minutes):

    data = normalize_data(raw)

    if data.empty:
        return pd.DataFrame()

    candles = data.resample(
        f"{minutes}min",
        label="right",
        closed="right"
    ).agg({

        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum"

    })

    candles = candles.dropna(
        subset=REQUIRED
    )

    # Remove potentially incomplete last candle
    if len(candles) > 1:
        candles = candles.iloc[:-1]

    return candles


# ==========================================
# FULL STOCK ANALYSIS
# ==========================================

def analyse_stock(ticker):

    stock = ticker.replace(".NS", "")

    try:

        raw = yf.download(
            ticker,
            period="5d",
            interval="1m",
            progress=False,
            auto_adjust=False,
            threads=False,
            prepost=False,
            timeout=25
        )

        if raw is None or raw.empty:

            return {
                "Stock": stock,
                "Signal": "NO DATA",
                "Data Status": "INVALID",
                "Reason": "No Yahoo Finance data"
            }

        df3 = make_timeframe(raw, 3)
        df5 = make_timeframe(raw, 5)

        if len(df3) < 50 or len(df5) < 50:

            return {
                "Stock": stock,
                "Signal": "INSUFFICIENT DATA",
                "Data Status": "INVALID",
                "3M Candles": len(df3),
                "5M Candles": len(df5),
                "Reason": "Insufficient completed candles"
            }

        result = confirm_signal(
            df3,
            df5
        )

        return {

            "Stock": stock,

            "Signal": result.get(
                "signal", "WAIT"
            ),

            "Strength": result.get(
                "strength", "NO TRADE"
            ),

            "Direction": result.get(
                "direction", "NEUTRAL"
            ),

            "Confidence": result.get(
                "confidence", 0
            ),

            "Bull 3M": result.get(
                "bullish_3m_score", 0
            ),

            "Bull 5M": result.get(
                "bullish_5m_score", 0
            ),

            "Bear 3M": result.get(
                "bearish_3m_score", 0
            ),

            "Bear 5M": result.get(
                "bearish_5m_score", 0
            ),

            "Entry": result.get("entry"),

            "Stop Loss": result.get("stop_loss"),

            "Target 1": result.get("target_1"),

            "Target 2": result.get("target_2"),

            "Risk Reward": result.get("risk_reward"),

            "Data Status": result.get(
                "data_status", "UNKNOWN"
            ),

            "3M Candles": len(df3),

            "5M Candles": len(df5),

            "Reason": result.get("reason", "")

        }

    except Exception as exc:

        return {
            "Stock": stock,
            "Signal": "ERROR",
            "Data Status": "INVALID",
            "Reason": str(exc)[:200]
        }


# ==========================================
# FULL TOP 200 SCANNER
# ==========================================

if top_df is not None:

    st.divider()

    st.subheader("2. AI Quality Analysis")

    st.write(
        "Every selected stock will be checked using "
        "3M + 5M indicators and V2.7 quality engine."
    )

    workers = st.slider(
        "Parallel Workers",
        min_value=1,
        max_value=5,
        value=2
    )

    if st.button(
        "🚀 START TOP 200 FULL AI ANALYSIS",
        type="primary",
        use_container_width=True
    ):

        tickers = top_df[
            "Yahoo Symbol"
        ].tolist()

        rows = []

        progress = st.progress(0)
        status = st.empty()

        total = len(tickers)

        with ThreadPoolExecutor(
            max_workers=workers
        ) as executor:

            futures = {
                executor.submit(
                    analyse_stock,
                    ticker
                ): ticker
                for ticker in tickers
            }

            for completed, future in enumerate(
                as_completed(futures),
                start=1
            ):

                try:
                    rows.append(future.result())

                except Exception as exc:

                    ticker = futures[future]

                    rows.append({
                        "Stock": ticker.replace(".NS", ""),
                        "Signal": "ERROR",
                        "Data Status": "INVALID",
                        "Reason": str(exc)[:200]
                    })

                progress.progress(
                    completed / total
                )

                status.text(
                    f"Analysing {completed}/{total} stocks"
                )

                # Small pause to reduce request pressure
                time.sleep(0.05)

        results = pd.DataFrame(rows)

        # Keep volume ranking order
        results = top_df[
            ["Rank", "Stock", "Volume", "Volume Date"]
        ].merge(
            results,
            on="Stock",
            how="left"
        )

        results = results.sort_values(
            "Rank"
        )

        st.session_state["v28_results"] = results

        progress.empty()
        status.empty()

        st.success(
            f"Analysis completed: {len(results)} stocks"
        )


# ==========================================
# RESULTS DASHBOARD
# ==========================================

results = st.session_state["v28_results"]

if results is not None:

    st.divider()

    st.subheader("📊 V2.8 Final Scanner Results")

    counts = results["Signal"].value_counts()

    strong_buy = int(
        (results["Strength"] == "STRONG BUY").sum()
    )

    strong_sell = int(
        (results["Strength"] == "STRONG SELL").sum()
    )

    normal_buy = int(
        counts.get("BUY", 0)
    ) - strong_buy

    normal_sell = int(
        counts.get("SELL", 0)
    ) - strong_sell

    wait = int(counts.get("WAIT", 0))

    errors = int(
        (~results["Data Status"].eq("OK")).sum()
    )

    a, b, c = st.columns(3)

    a.metric("Strong BUY", strong_buy)
    b.metric("Strong SELL", strong_sell)
    c.metric("Normal BUY", normal_buy)

    d, e, f = st.columns(3)

    d.metric("Normal SELL", normal_sell)
    e.metric("WAIT", wait)
    f.metric("Data Errors", errors)

    st.divider()

    # FILTER

    filter_option = st.selectbox(
        "Select Signal",
        [
            "ALL",
            "STRONG BUY",
            "STRONG SELL",
            "BUY",
            "SELL",
            "WAIT",
            "ERRORS"
        ]
    )

    if filter_option == "STRONG BUY":

        view = results[
            results["Strength"] == "STRONG BUY"
        ]

    elif filter_option == "STRONG SELL":

        view = results[
            results["Strength"] == "STRONG SELL"
        ]

    elif filter_option in ["BUY", "SELL", "WAIT"]:

        view = results[
            results["Signal"] == filter_option
        ]

    elif filter_option == "ERRORS":

        view = results[
            results["Data Status"] != "OK"
        ]

    else:

        view = results

    if "Confidence" in view.columns:

        view = view.sort_values(
            "Confidence",
            ascending=False
        )

    st.dataframe(
        view,
        use_container_width=True,
        hide_index=True
    )

    # ======================================
    # QUALITY REPORT
    # ======================================

    st.divider()

    st.subheader("🔍 Analysis Completion Report")

    valid = int(
        (results["Data Status"] == "OK").sum()
    )

    invalid = len(results) - valid

    x, y, z = st.columns(3)

    x.metric("Total Selected", len(results))
    y.metric("Successfully Analysed", valid)
    z.metric("Failed / Missing", invalid)

    if len(results) == 200 and valid == 200:

        st.success(
            "All 200 stocks successfully analysed."
        )

    else:

        st.warning(
            f"Only {valid} of {len(results)} "
            "stocks passed the data quality check."
        )

    # ======================================
    # CSV EXPORT
    # ======================================

    st.download_button(

        "📥 DOWNLOAD V2.8 FULL RESULTS CSV",

        data=results.to_csv(
            index=False
        ).encode("utf-8"),

        file_name="nse_top200_v28_results.csv",

        mime="text/csv",

        use_container_width=True
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "NSE TOP 200 AI SCANNER V2.8 | FREE DATA EDITION"
)

st.caption(
    "Rule-based technical scoring, not a prediction "
    "or guaranteed trading signal. Verify data freshness "
    "and paper trade before using real capital."
  )
