
import streamlit as st
import pandas as pd
import yfinance as yf
import time

from concurrent.futures import ThreadPoolExecutor, as_completed

from universe_engine import get_top_200_volume_stocks
from backtest_engine import (
    backtest_stock,
    calculate_backtest_metrics
)


# ==========================================
# NSE TOP 200 BACKTESTER V2.9
# 3 MIN + 5 MIN
# ==========================================

st.set_page_config(
    page_title="NSE Top 200 Backtester V2.9",
    page_icon="📊",
    layout="wide"
)

st.title("📊 NSE TOP 200 AI BACKTESTER V2.9")

st.caption(
    "FREE DATA | TOP 200 VOLUME | 3M + 5M "
    "| HISTORICAL SIGNAL BACKTEST"
)

st.warning(
    "Yahoo Finance data is delayed/latest available, "
    "not guaranteed real-time. Backtest results are historical "
    "simulations, not guaranteed future performance."
)


# ==========================================
# SESSION STATE
# ==========================================

if "v29_top" not in st.session_state:
    st.session_state["v29_top"] = None

if "v29_results" not in st.session_state:
    st.session_state["v29_results"] = None

if "v29_trades" not in st.session_state:
    st.session_state["v29_trades"] = None


# ==========================================
# SETTINGS
# ==========================================

st.sidebar.header("Backtest Settings")

timeframes = st.sidebar.multiselect(
    "Select Timeframes",
    ["3M", "5M"],
    default=["3M", "5M"]
)

max_holding = st.sidebar.slider(
    "Maximum Holding Candles",
    min_value=5,
    max_value=60,
    value=20
)

workers = st.sidebar.slider(
    "Parallel Workers",
    min_value=1,
    max_value=5,
    value=2
)


# ==========================================
# LOAD TOP 200 VOLUME
# ==========================================

st.subheader("1. NSE Top 200 Volume Ranking")

if st.button(
    "🔄 LOAD TOP 200 STOCKS",
    type="primary",
    use_container_width=True
):

    progress = st.progress(0)
    status = st.empty()

    try:

        def update_progress(value):
            progress.progress(min(float(value), 1.0))
            status.text(
                f"Loading volume ranking: {value * 100:.0f}%"
            )

        top_df, missing_df = get_top_200_volume_stocks(
            progress_callback=update_progress
        )

        if top_df is None or len(top_df) != 200:
            raise ValueError(
                "Verified Top 200 list is unavailable."
            )

        st.session_state["v29_top"] = top_df.copy()
        st.session_state["v29_results"] = None
        st.session_state["v29_trades"] = None

        st.session_state["v29_missing"] = missing_df

        progress.empty()
        status.empty()

        st.success("Top 200 stocks loaded successfully.")

    except Exception as exc:

        progress.empty()
        status.empty()

        st.error(f"Volume ranking error: {exc}")


top_df = st.session_state["v29_top"]

if top_df is not None:

    st.metric("Selected Stocks", len(top_df))

    st.dataframe(
        top_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "📥 Download Top 200 CSV",
        data=top_df.to_csv(index=False).encode("utf-8"),
        file_name="v29_top200_volume.csv",
        mime="text/csv"
    )


# ==========================================
# DATA NORMALIZATION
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

    data = data.dropna(subset=REQUIRED)

    data = data[
        (data["Close"] > 0) &
        (data["High"] >= data["Low"]) &
        (data["Volume"] >= 0)
    ]

    if not isinstance(data.index, pd.DatetimeIndex):
        return pd.DataFrame()

    return data.sort_index()


# ==========================================
# TIMEFRAME CONVERSION
# ==========================================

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

    candles = candles.dropna(subset=REQUIRED)

    # Remove potentially incomplete final candle
    if len(candles) > 1:
        candles = candles.iloc[:-1]

    return candles


# ==========================================
# SINGLE STOCK BACKTEST
# ==========================================

def analyse_stock(ticker, max_holding):

    stock = ticker.replace(".NS", "")

    all_trades = []
    summaries = []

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

            return [], [{
                "Stock": stock,
                "Timeframe": "ALL",
                "Status": "NO DATA",
                "Candles": 0,
                "Trades": 0,
                "Win Rate %": 0,
                "Net R": 0,
                "Average R": 0,
                "Max Drawdown R": 0,
                "Reason": "Yahoo Finance returned no data"
            }]

        for tf in ["3M", "5M"]:

            minutes = 3 if tf == "3M" else 5

            df = make_timeframe(raw, minutes)

            if len(df) < 50:

                summaries.append({
                    "Stock": stock,
                    "Timeframe": tf,
                    "Status": "INSUFFICIENT DATA",
                    "Candles": len(df),
                    "Trades": 0,
                    "Win Rate %": 0,
                    "Net R": 0,
                    "Average R": 0,
                    "Max Drawdown R": 0,
                    "Reason": "Less than 50 completed candles"
                })

                continue

            trades = backtest_stock(
                df,
                stock=stock,
                max_holding_candles=max_holding
            )

            if trades is None:
                trades = pd.DataFrame()

            if not trades.empty:

                trades["Timeframe"] = tf
                all_trades.extend(
                    trades.to_dict("records")
                )

            metrics = calculate_backtest_metrics(trades)

            summaries.append({

                "Stock": stock,
                "Timeframe": tf,
                "Status": "OK",
                "Candles": len(df),
                "Trades": metrics.get("Total Trades", 0),
                "Win Rate %": metrics.get("Win Rate %", 0),
                "Net R": metrics.get("Net R", 0),
                "Average R": metrics.get("Average R", 0),
                "Max Drawdown R": metrics.get(
                    "Max Drawdown R", 0
                ),
                "Reason": ""

            })

        return all_trades, summaries

    except Exception as exc:

        return [], [{
            "Stock": stock,
            "Timeframe": "ALL",
            "Status": "ERROR",
            "Candles": 0,
            "Trades": 0,
            "Win Rate %": 0,
            "Net R": 0,
            "Average R": 0,
            "Max Drawdown R": 0,
            "Reason": str(exc)[:200]
        }]


# ==========================================
# START BACKTEST
# ==========================================

if top_df is not None:

    st.divider()

    st.subheader("2. Historical Backtesting")

    st.write(
        "Each stock is tested separately on 3-minute "
        "and 5-minute completed candles."
    )

    if not timeframes:
        st.warning("Select at least one timeframe in the sidebar.")

    if st.button(
        "🚀 START V2.9 BACKTEST",
        type="primary",
        use_container_width=True,
        disabled=not bool(timeframes)
    ):

        tickers = top_df["Yahoo Symbol"].tolist()

        all_trade_rows = []
        all_summary_rows = []

        progress = st.progress(0)
        status = st.empty()

        total = len(tickers)

        with ThreadPoolExecutor(
            max_workers=workers
        ) as executor:

            futures = {
                executor.submit(
                    analyse_stock,
                    ticker,
                    max_holding
                ): ticker
                for ticker in tickers
            }

            for completed, future in enumerate(
                as_completed(futures),
                start=1
            ):

                try:

                    trades, summaries = future.result()

                    all_trade_rows.extend(trades)

                    # Keep only selected timeframes
                    for row in summaries:
                        if (
                            row["Timeframe"] == "ALL"
                            or row["Timeframe"] in timeframes
                        ):
                            all_summary_rows.append(row)

                except Exception as exc:

                    ticker = futures[future]

                    all_summary_rows.append({
                        "Stock": ticker.replace(".NS", ""),
                        "Timeframe": "ALL",
                        "Status": "ERROR",
                        "Candles": 0,
                        "Trades": 0,
                        "Win Rate %": 0,
                        "Net R": 0,
                        "Average R": 0,
                        "Max Drawdown R": 0,
                        "Reason": str(exc)[:200]
                    })

                progress.progress(completed / total)

                status.text(
                    f"Backtesting {completed}/{total} stocks"
                )

                time.sleep(0.05)

        summary_df = pd.DataFrame(all_summary_rows)
        trades_df = pd.DataFrame(all_trade_rows)

        if not summary_df.empty:

            summary_df = summary_df.merge(
                top_df[["Rank", "Stock", "Volume"]],
                on="Stock",
                how="left"
            )

            summary_df = summary_df.sort_values(
                ["Timeframe", "Rank"]
            )

        st.session_state["v29_results"] = summary_df
        st.session_state["v29_trades"] = trades_df

        progress.empty()
        status.empty()

        st.success(
            f"Backtest completed for {len(tickers)} selected stocks."
        )


# ==========================================
# RESULTS
# ==========================================

results = st.session_state["v29_results"]
trades = st.session_state["v29_trades"]

if results is not None:

    st.divider()

    st.subheader("3. Backtest Performance Dashboard")

    valid = results[
        results["Status"] == "OK"
    ]

    if trades is not None and not trades.empty:

        total_trades = len(trades)

        wins = int(
            (trades["R Multiple"] > 0).sum()
        )

        losses = int(
            (trades["R Multiple"] < 0).sum()
        )

        win_rate = (
            wins / total_trades * 100
            if total_trades else 0
        )

        net_r = trades["R Multiple"].sum()

        avg_r = trades["R Multiple"].mean()

        equity = trades["R Multiple"].cumsum()
        drawdown = equity - equity.cummax()
        max_dd = abs(drawdown.min())

    else:

        total_trades = 0
        wins = 0
        losses = 0
        win_rate = 0
        net_r = 0
        avg_r = 0
        max_dd = 0

    a, b, c = st.columns(3)

    a.metric("Total Trades", total_trades)
    b.metric("Winning Trades", wins)
    c.metric("Losing Trades", losses)

    d, e, f = st.columns(3)

    d.metric("Win Rate", f"{win_rate:.2f}%")
    e.metric("Net R", f"{net_r:.2f} R")
    f.metric("Average R", f"{avg_r:.2f} R")

    st.metric(
        "Maximum Drawdown",
        f"{max_dd:.2f} R"
    )

    # ======================================
    # TIMEFRAME COMPARISON
    # ======================================

    st.divider()

    st.subheader("4. 3M vs 5M Performance")

    valid_results = results[
        results["Status"] == "OK"
    ]

    if not valid_results.empty:

        comparison = valid_results.groupby(
            "Timeframe"
        ).agg({

            "Trades": "sum",
            "Win Rate %": "mean",
            "Net R": "sum",
            "Average R": "mean",
            "Max Drawdown R": "max"

        }).reset_index()

        st.dataframe(
            comparison.round(2),
            use_container_width=True,
            hide_index=True
        )

    # ======================================
    # STOCK RANKING
    # ======================================

    st.divider()

    st.subheader("5. Stock Performance Ranking")

    selected_tf = st.selectbox(
        "Select Timeframe for Ranking",
        ["ALL", "3M", "5M"]
    )

    if selected_tf == "ALL":
        ranking = valid_results.copy()
    else:
        ranking = valid_results[
            valid_results["Timeframe"] == selected_tf
        ].copy()

    if not ranking.empty:

        ranking = ranking.sort_values(
            ["Net R", "Win Rate %"],
            ascending=[False, False]
        )

        st.dataframe(
            ranking,
            use_container_width=True,
            hide_index=True
        )

    # ======================================
    # TRADE HISTORY
    # ======================================

    st.divider()

    st.subheader("6. Complete Trade History")

    if trades is not None and not trades.empty:

        trade_tf = st.selectbox(
            "Trade History Timeframe",
            ["ALL", "3M", "5M"]
        )

        trade_view = trades.copy()

        if trade_tf != "ALL":
            trade_view = trade_view[
                trade_view["Timeframe"] == trade_tf
            ]

        st.dataframe(
            trade_view,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "📥 DOWNLOAD TRADE HISTORY CSV",
            data=trade_view.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="v29_trade_history.csv",
            mime="text/csv",
            use_container_width=True
        )

    else:

        st.info(
            "No completed trades found in the selected historical data."
        )

    # ======================================
    # DATA QUALITY REPORT
    # ======================================

    st.divider()

    st.subheader("7. Data Quality Report")

    x, y = st.columns(2)

    x.metric(
        "Successful Timeframe Tests",
        len(valid_results)
    )

    y.metric(
        "Failed / Insufficient Tests",
        len(results) - len(valid_results)
    )

    st.dataframe(
        results[
            results["Status"] != "OK"
        ],
        use_container_width=True,
        hide_index=True
    )

    # ======================================
    # EXPORT SUMMARY
    # ======================================

    st.download_button(
        "📥 DOWNLOAD BACKTEST SUMMARY CSV",
        data=results.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="v29_backtest_summary.csv",
        mime="text/csv",
        use_container_width=True
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "NSE TOP 200 BACKTESTER V2.9 | 3M + 5M | FREE DATA"
)

st.caption(
    "Historical simulation only. Results exclude brokerage, "
    "STT, exchange charges, GST, slippage and market impact. "
    "Past performance does not guarantee future results."
  )
