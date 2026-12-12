
import streamlit as st
import pandas as pd
import requests
from io import StringIO

# =====================================
# NIFTY 200 AUTO STOCK LOADER
# =====================================

NIFTY200_URL = (
    "https://www.niftyindices.com/IndexConstituent/"
    "ind_nifty200list.csv"
)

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

    df = pd.read_csv(StringIO(response.text))

    if "Symbol" not in df.columns:
        raise ValueError("Symbol column not found")

    symbols = (
        df["Symbol"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )

    return sorted(symbols)


# =====================================
# STREAMLIT DISPLAY
# =====================================

st.subheader("📊 NIFTY 200 AUTO STOCK LOADER")

try:

    nifty200_symbols = load_nifty200_symbols()

    st.success(
        f"Successfully loaded {len(nifty200_symbols)} stocks"
    )

    # Yahoo Finance symbols
    tickers = [
        symbol + ".NS"
        for symbol in nifty200_symbols
    ]

    st.metric(
        "NIFTY 200 Stocks",
        len(tickers)
    )

    with st.expander("View All Stocks"):
        st.dataframe(
            pd.DataFrame({
                "Stock": nifty200_symbols,
                "Yahoo Symbol": tickers
            }),
            use_container_width=True
        )

except Exception as e:

    st.error(f"NIFTY 200 Loading Error: {e}")

    nifty200_symbols = []
    tickers = []
    
