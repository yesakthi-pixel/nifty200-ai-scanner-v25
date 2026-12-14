
import streamlit as st
import pandas as pd
import requests

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from zoneinfo import ZoneInfo

from scanner_engine_v35 import scan_stock


# ==========================================
# NIFTY 200 AI SCANNER V3.5
# ==========================================

st.set_page_config(
    page_title="NIFTY 200 AI Scanner V3.5",
    page_icon="📈",
    layout="wide"
)

IST = ZoneInfo("Asia/Kolkata")

NIFTY200_URL = (
    "https://www.niftyindices.com/IndexConstituent/"
    "ind_nifty200list.csv"
)

MAX_WORKERS = 5


# ==========================================
# CUSTOM STYLE
# ==========================================

st.markdown("""
<style>
.metric-card {
    padding: 12px;
    border-radius: 10px;
    border: 1px solid #444;
}
div[data-testid="stMetric"] {
    background-color: rgba(128,128,128,0.08);
    padding: 12px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================

st.title("📈 NIFTY 200 AI SCANNER V3.5")

st.caption(
    "4 Condition Match Tracker | 5-Minute | "
    "EMA 9/21 | VWAP | RSI | Relative Volume"
)

st.info(
    "V3.5: ஒவ்வொரு Condition Match ஆன நேரம் மற்றும் விலை, "
    "நான்கு Conditions ஒரே Candle-ல் Match ஆன நேரம் ஆகியவை காட்டப்படும்."
)


# ==========================================
# LOAD NIFTY 200 STOCKS
# ==========================================

@st.cache_data(ttl=86400)
def load_nifty200_symbols():

    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "text/csv,*/*"
    }

    response = requests.get(
        NIFTY200_URL,
        headers=headers,
        timeout=20
    )

    response.raise_for_status()

    from io import StringIO

    stocks = pd.read_csv(StringIO(response.text))

    stocks.columns = [
        str(col).strip().upper()
        for col in stocks.columns
    ]

    if "SYMBOL" not in stocks.columns:
        raise ValueError("NIFTY 200 SYMBOL column not found")

    symbols = (
        stocks["SYMBOL"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )

    return sorted(symbols)


# ==========================================
# SCAN ALL STOCKS
# ==========================================

def run_scanner(symbols):

    results = []

    progress = st.progress(0)
    status = st.empty()

    total = len(symbols)
    completed = 0

    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        futures = {
            executor.submit(scan_stock, symbol): symbol
            for symbol in symbols
        }

        for future in as_completed(futures):

            symbol = futures[future]

            try:
                result = future.result()

                if result:
                    results.append(result)

            except Exception as error:

                results.append({
                    "Stock": symbol,
                    "Signal": "WAIT",
                    "Data Status": "ERROR",
                    "Error": str(error)
                })

            completed += 1

            progress.progress(
                completed / total
            )

            status.text(
                f"Scanning: {completed}/{total} - {symbol}"
            )

    progress.empty()
    status.empty()

    return pd.DataFrame(results)


# ==========================================
# LOAD STOCK UNIVERSE
# ==========================================

try:

    symbols = load_nifty200_symbols()

    st.success(
        f"NIFTY 200 Universe Loaded: {len(symbols)} Stocks"
    )

except Exception as error:

    st.error(
        f"NIFTY 200 Stock List Load Failed: {error}"
    )

    st.stop()


# ==========================================
# SCAN CONTROLS
# ==========================================

col1, col2 = st.columns([2, 1])

with col1:

    st.write(
        f"**Universe:** NIFTY 200 | "
        f"**Workers:** {MAX_WORKERS}"
    )

with col2:

    scan_button = st.button(
        "🔄 START FULL SCAN",
        type="primary",
        use_container_width=True
    )


if "scanner_results_v35" not in st.session_state:
    st.session_state["scanner_results_v35"] = None


if scan_button:

    with st.spinner("Scanning NIFTY 200 stocks..."):

        scanned_df = run_scanner(symbols)

        st.session_state["scanner_results_v35"] = scanned_df

        st.session_state["scan_time_v35"] = (
            datetime.now(IST).strftime(
                "%d-%m-%Y %I:%M:%S %p"
            )
        )


# ==========================================
# DISPLAY RESULTS
# ==========================================

df = st.session_state["scanner_results_v35"]


if df is None:

    st.warning(
        "முதலில் START FULL SCAN Button அழுத்துங்கள்."
    )

    st.stop()


if df.empty:

    st.warning("Scanner results கிடைக்கவில்லை.")

    st.stop()


# ==========================================
# SUMMARY METRICS
# ==========================================

def count_signal(value):

    if "Signal" not in df.columns:
        return 0

    return int(
        (df["Signal"] == value).sum()
    )


def count_status(value):

    if "Data Status" not in df.columns:
        return 0

    return int(
        (df["Data Status"] == value).sum()
    )


buy_count = count_signal("BUY")
sell_count = count_signal("SELL")
wait_count = count_signal("WAIT")

fresh_count = count_status("FRESH")
delayed_count = count_status("DELAYED")
stale_count = count_status("STALE")
closed_count = count_status("MARKET CLOSED")
error_count = count_status("ERROR")


st.subheader("📊 Scanner Summary")

m1, m2, m3, m4 = st.columns(4)

m1.metric("Total Scanned", len(df))
m2.metric("BUY Signals", buy_count)
m3.metric("SELL Signals", sell_count)
m4.metric("WAIT", wait_count)


# ==========================================
# DATA FRESHNESS MONITOR
# ==========================================

st.subheader("🕒 Data Freshness Monitor")

f1, f2, f3, f4 = st.columns(4)

f1.metric("FRESH", fresh_count)
f2.metric("DELAYED", delayed_count)
f3.metric("STALE", stale_count)
f4.metric("MARKET CLOSED", closed_count)

st.caption(
    f"Last Scan Time: "
    f"{st.session_state.get('scan_time_v35', 'N/A')}"
)

st.caption(
    "Data Source: Yahoo Finance | 5-Minute Candles | "
    "Real-time data guarantee இல்லை."
)


# ==========================================
# SIGNAL FILTERS
# ==========================================

st.divider()

st.subheader("🔎 Signal Results")

filter1, filter2 = st.columns(2)

with filter1:

    signal_filter = st.selectbox(
        "Signal Filter",
        [
            "BUY + SELL",
            "BUY",
            "SELL",
            "ALL",
            "WAIT"
        ],
        index=0
    )

with filter2:

    freshness_filter = st.selectbox(
        "Data Status Filter",
        [
            "ALL",
            "FRESH",
            "DELAYED",
            "STALE",
            "MARKET CLOSED",
            "ERROR"
        ],
        index=0
    )


filtered_df = df.copy()


if signal_filter == "BUY + SELL":

    filtered_df = filtered_df[
        filtered_df["Signal"].isin(["BUY", "SELL"])
    ]

elif signal_filter in ["BUY", "SELL", "WAIT"]:

    filtered_df = filtered_df[
        filtered_df["Signal"] == signal_filter
    ]


if freshness_filter != "ALL":

    filtered_df = filtered_df[
        filtered_df["Data Status"] == freshness_filter
    ]


# ==========================================
# MAIN RESULT TABLE
# ==========================================

main_columns = [
    "Stock",
    "Signal",
    "Current Price",
    "Entry Price",
    "Signal Time",
    "EMA9",
    "EMA21",
    "VWAP",
    "RSI",
    "RVOL",
    "BUY_MATCH_COUNT",
    "SELL_MATCH_COUNT",
    "Data Status"
]

# Match count columns are generated by the engine.
# If they are not present, omit them.
main_columns = [
    col for col in main_columns
    if col in filtered_df.columns
]


if filtered_df.empty:

    st.warning(
        "இந்த Filter-க்கு பொருத்தமான Results இல்லை. "
        "BUY / SELL இல்லை என்றால் WAIT Stocks மறைக்கப்படும்."
    )

else:

    st.dataframe(
        filtered_df[main_columns],
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# INDIVIDUAL STOCK CONDITION TRACKER
# ==========================================

st.divider()

st.subheader("🎯 4 Condition Match Tracker")

stock_options = sorted(
    df["Stock"].dropna().astype(str).unique().tolist()
)

selected_stock = st.selectbox(
    "Select Stock",
    stock_options
)

stock_row = df[
    df["Stock"].astype(str) == selected_stock
].iloc[0]


def show_detail(label, time_key, price_key):

    match_time = stock_row.get(time_key, "N/A")
    match_price = stock_row.get(price_key, None)

    if pd.isna(match_price):
        match_price = "N/A"

    return {
        "Condition": label,
        "Match Time": match_time,
        "Match Price": match_price
    }


tracker_side = st.radio(
    "Select Condition Direction",
    ["BUY Conditions", "SELL Conditions"],
    horizontal=True
)


if tracker_side == "BUY Conditions":

    detail_rows = [

        show_detail(
            "EMA 9 > EMA 21",
            "BUY EMA Match Time",
            "BUY EMA Match Price"
        ),

        show_detail(
            "Price > VWAP",
            "BUY VWAP Match Time",
            "BUY VWAP Match Price"
        ),

        show_detail(
            "RSI > 60",
            "BUY RSI Match Time",
            "BUY RSI Match Price"
        ),

        show_detail(
            "Relative Volume > 1.5",
            "BUY RVOL Match Time",
            "BUY RVOL Match Price"
        )

    ]

    full_time_key = "BUY 4 Condition Match Time"
    full_price_key = "BUY 4 Condition Match Price"

else:

    detail_rows = [

        show_detail(
            "EMA 9 < EMA 21",
            "SELL EMA Match Time",
            "SELL EMA Match Price"
        ),

        show_detail(
            "Price < VWAP",
            "SELL VWAP Match Time",
            "SELL VWAP Match Price"
        ),

        show_detail(
            "RSI < 40",
            "SELL RSI Match Time",
            "SELL RSI Match Price"
        ),

        show_detail(
            "Relative Volume > 1.5",
            "SELL RVOL Match Time",
            "SELL RVOL Match Price"
        )

    ]

    full_time_key = "SELL 4 Condition Match Time"
    full_price_key = "SELL 4 Condition Match Price"


detail_df = pd.DataFrame(detail_rows)

st.dataframe(
    detail_df,
    use_container_width=True,
    hide_index=True
)


# ==========================================
# ALL FOUR CONDITIONS MATCH
# ==========================================

st.subheader("✅ All 4 Conditions Match")

full_match_time = stock_row.get(
    full_time_key,
    "Not Matched"
)

full_match_price = stock_row.get(
    full_price_key,
    None
)

if pd.isna(full_match_price):
    full_match_price = "N/A"


c1, c2 = st.columns(2)

c1.metric(
    "4 Condition Match Time",
    str(full_match_time)
)

c2.metric(
    "4 Condition Match Price",
    str(full_match_price)
)


# ==========================================
# ENTRY PRICE AND SIGNAL
# ==========================================

st.subheader("🎯 Final Signal Details")

s1, s2, s3 = st.columns(3)

s1.metric(
    "Final Signal",
    str(stock_row.get("Signal", "WAIT"))
)

entry_price = stock_row.get("Entry Price", None)

if pd.isna(entry_price):
    entry_price = "N/A"

s2.metric(
    "Entry Price",
    str(entry_price)
)

s3.metric(
    "Signal Time",
    str(stock_row.get("Signal Time", "N/A"))
)


# ==========================================
# CANDLE AND DATA DETAILS
# ==========================================

st.subheader("🕒 Candle Information")

candle_columns = [
    "Last Candle Time",
    "Candle Close Time",
    "Data Fetched At",
    "Data Age (Min)",
    "Data Status"
]

candle_data = []

for column in candle_columns:

    if column in stock_row.index:

        candle_data.append({
            "Field": column,
            "Value": stock_row[column]
        })


if candle_data:

    st.dataframe(
        pd.DataFrame(candle_data),
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# CSV DOWNLOAD
# ==========================================

st.divider()

st.subheader("📥 Download Results")

csv_data = df.to_csv(
    index=False
).encode("utf-8-sig")

st.download_button(
    label="⬇️ Download Full Scanner CSV",
    data=csv_data,
    file_name="nifty200_v35_results.csv",
    mime="text/csv",
    use_container_width=True
)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "NIFTY 200 AI SCANNER V3.5 | "
    "4 Condition Match Tracker | "
    "Yahoo Finance Data"
)

st.caption(
    "குறிப்பு: இது Technical Scanner மட்டுமே. "
    "BUY / SELL Signal என்பது லாப உத்தரவாதம் அல்ல. "
    "Trade செய்வதற்கு முன் தனியாக சரிபார்க்கவும்."
)
