
import streamlit as st
import pandas as pd
import requests
import re
import io
import zipfile

from urllib.parse import urljoin
from io import StringIO
from datetime import datetime
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed

from scanner_engine import scan_stock


# ==================================================
# V3.3 CONFIG
# ==================================================

IST = ZoneInfo("Asia/Kolkata")

NSE_REPORT_URL = "https://www.nseindia.com/all-reports"

NIFTY200_URL = (
    "https://www.niftyindices.com/IndexConstituent/"
    "ind_nifty200list.csv"
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/"
}


# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="NIFTY 200 AI SCANNER V3.3",
    page_icon="📈",
    layout="wide"
)

st.title("📈 NIFTY 200 AI SCANNER V3.3")

st.caption(
    "NSE AUTO DATA | YAHOO 5M | EMA 9/21 | VWAP | "
    "RSI | RELATIVE VOLUME | DATA VALIDATION"
)

st.info(
    "Yahoo Finance: Intraday data. "
    "NSE Bhavcopy: Official daily reference data. "
    "Neither source is assumed to be guaranteed live."
)


# ==================================================
# NIFTY 200 STOCK LOADER
# ==================================================

@st.cache_data(ttl=86400, show_spinner=False)
def load_symbols():

    response = requests.get(
        NIFTY200_URL,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=25
    )

    response.raise_for_status()

    data = pd.read_csv(
        StringIO(response.text)
    )

    col = next(
        (c for c in data.columns if "symbol" in c.lower()),
        None
    )

    if col is None:
        raise ValueError("NIFTY 200 Symbol column missing")

    return (
        data[col]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )


# ==================================================
# NSE SESSION
# ==================================================

def create_nse_session():

    session = requests.Session()
    session.headers.update(HEADERS)

    session.get(
        "https://www.nseindia.com/",
        timeout=20
    )

    return session


# ==================================================
# FIND OFFICIAL NSE BHAVCOPY
# ==================================================

def discover_nse_bhavcopy(session):

    response = session.get(
        NSE_REPORT_URL,
        timeout=30
    )

    response.raise_for_status()

    html = response.text

    # Find official CM UDiFF ZIP link
    matches = re.findall(
        r"""href\s*=\s*["']([^"']*BhavCopy_NSE_CM_[^"']*\.csv\.zip[^"']*)["']""",
        html,
        flags=re.IGNORECASE
    )

    if not matches:

        # Some report page versions expose the filename
        # without a directly visible href.
        matches = re.findall(
            r"""["']([^"']*BhavCopy_NSE_CM_[^"']*\.csv\.zip)["']""",
            html,
            flags=re.IGNORECASE
        )

    if not matches:

        raise RuntimeError(
            "NSE Bhavcopy link not found in report page. "
            "Use manual CSV upload fallback."
        )

    url = urljoin(
        NSE_REPORT_URL,
        matches[0]
    )

    if not url.startswith("https://"):
        raise ValueError("Invalid NSE download URL")

    return url


# ==================================================
# DOWNLOAD NSE ZIP
# ==================================================

def download_nse_zip(session, url):

    response = session.get(
        url,
        timeout=45
    )

    response.raise_for_status()

    content = response.content

    if not zipfile.is_zipfile(io.BytesIO(content)):

        raise ValueError(
            "NSE response is not a valid ZIP file"
        )

    return content


# ==================================================
# READ ZIP CSV
# ==================================================

def read_nse_zip(content):

    with zipfile.ZipFile(
        io.BytesIO(content)
    ) as archive:

        files = [
            f for f in archive.namelist()
            if f.lower().endswith(".csv")
        ]

        if not files:
            raise ValueError("CSV not found inside ZIP")

        with archive.open(files[0]) as file:

            df = pd.read_csv(
                file,
                low_memory=False
            )

    df.columns = [
        str(c).strip().upper()
        for c in df.columns
    ]

    return df


# ==================================================
# NORMALIZE NSE UDIFF
# ==================================================

def normalize_nse_data(df):

    aliases = {

        "SYMBOL": [
            "TCKRSYMB",
            "TCKR_SYMB",
            "SYMBOL"
        ],

        "SERIES": [
            "SCTYSRS",
            "SCTY_SRS",
            "SERIES"
        ],

        "OPEN": [
            "OPNPRIC",
            "OPN_PRC",
            "OPEN"
        ],

        "HIGH": [
            "HGPRIC",
            "HGHPRIC",
            "HGH_PRC",
            "HIGH"
        ],

        "LOW": [
            "LWPRIC",
            "LOWPRIC",
            "LW_PRC",
            "LOW"
        ],

        "CLOSE": [
            "CLSPRIC",
            "CLS_PRC",
            "CLOSE"
        ],

        "VOLUME": [
            "TTLTRADGVOL",
            "TTL_TRADG_VOL",
            "TOTTRDQTY",
            "TTL_TRD_QNTY",
            "VOLUME"
        ],

        "DATE": [
            "TRDDT",
            "TRD_DT",
            "TRADDT",
            "TRADINGDATE",
            "TRADE_DATE"
        ]
    }

    rename = {}

    for standard, options in aliases.items():

        for option in options:

            if option in df.columns:
                rename[option] = standard
                break

    df = df.rename(columns=rename)

    if "SYMBOL" not in df.columns:
        raise ValueError("NSE Symbol column missing")

    if "CLOSE" not in df.columns:
        raise ValueError("NSE Close column missing")

    if "SERIES" in df.columns:

        df["SERIES"] = (
            df["SERIES"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        df = df[
            df["SERIES"] == "EQ"
        ].copy()

    for col in ["OPEN", "HIGH", "LOW", "CLOSE", "VOLUME"]:

        if col in df.columns:

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

    if "DATE" in df.columns:

        df["DATE"] = pd.to_datetime(
            df["DATE"],
            errors="coerce",
            dayfirst=True
        )

    df["SYMBOL"] = (
        df["SYMBOL"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    return df.dropna(
        subset=["CLOSE"]
    )


# ==================================================
# NSE AUTO FETCH
# ==================================================

def fetch_nse_data():

    session = create_nse_session()

    url = discover_nse_bhavcopy(
        session
    )

    zip_content = download_nse_zip(
        session,
        url
    )

    raw = read_nse_zip(
        zip_content
    )

    df = normalize_nse_data(raw)

    if df.empty:
        raise ValueError("NSE data is empty")

    df = df.drop_duplicates(
        subset=["SYMBOL"],
        keep="last"
    )

    return df, url


# ==================================================
# MANUAL NSE CSV LOADER
# ==================================================

def load_manual_nse(file):

    raw = pd.read_csv(file)

    return normalize_nse_data(raw)


# ==================================================
# NIFTY 200 NSE FILTER
# ==================================================

def filter_nse_stocks(nse_df, symbols):

    symbol_set = {
        str(s).replace(".NS", "").strip().upper()
        for s in symbols
    }

    result = nse_df[
        nse_df["SYMBOL"].isin(symbol_set)
    ].copy()

    rename = {
        "SYMBOL": "Stock",
        "CLOSE": "NSE Close",
        "OPEN": "NSE Open",
        "HIGH": "NSE High",
        "LOW": "NSE Low",
        "VOLUME": "NSE Volume",
        "DATE": "NSE Date"
    }

    result = result.rename(
        columns=rename
    )

    return result.reset_index(drop=True)


# ==================================================
# YAHOO VS NSE DAILY REFERENCE
# ==================================================

def compare_yahoo_nse(yahoo_df, nse_df):

    yahoo = yahoo_df.copy()
    nse = nse_df.copy()

    yahoo["Stock"] = (
        yahoo["Stock"]
        .astype(str)
        .str.replace(".NS", "", regex=False)
        .str.strip()
        .str.upper()
    )

    result = yahoo.merge(
        nse,
        on="Stock",
        how="left"
    )

    result["NSE Match"] = (
        result["NSE Close"].notna()
    )

    result["Daily Close Difference %"] = (
        (
            result["Price"] - result["NSE Close"]
        )
        / result["NSE Close"].replace(0, float("nan"))
    ) * 100

    result["Reference Status"] = "UNMATCHED"

    result.loc[
        result["NSE Match"],
        "Reference Status"
    ] = "NSE REFERENCE AVAILABLE"

    return result


# ==================================================
# CURRENT TIME
# ==================================================

st.divider()

st.write(
    "🕒 Current IST:",
    datetime.now(IST).strftime(
        "%d-%m-%Y %H:%M:%S"
    )
)


# ==================================================
# SCANNER CONTROL
# ==================================================

st.header("🔍 NIFTY 200 SCANNER")

if st.button(
    "🚀 START NIFTY 200 SCAN",
    type="primary",
    use_container_width=True
):

    try:

        symbols = load_symbols()

        results = []

        progress = st.progress(0)

        status = st.empty()

        with ThreadPoolExecutor(
            max_workers=5
        ) as executor:

            futures = {
                executor.submit(scan_stock, s): s
                for s in symbols
            }

            for i, future in enumerate(
                as_completed(futures),
                start=1
            ):

                symbol = futures[future]

                try:
                    result = future.result()

                except Exception as e:

                    result = {
                        "Stock": symbol,
                        "Signal": "WAIT",
                        "Original Signal": "WAIT",
                        "Data Status": "STALE",
                        "Reason": str(e)[:150]
                    }

                results.append(result)

                progress.progress(
                    i / len(symbols)
                )

                status.write(
                    f"Scanning {i}/{len(symbols)}: {symbol}"
                )

        df = pd.DataFrame(results)

        for col, default in {
            "Signal": "WAIT",
            "Original Signal": "WAIT",
            "Data Status": "STALE",
            "BUY Score": 0,
            "SELL Score": 0
        }.items():

            if col not in df.columns:
                df[col] = default

        st.session_state["v33_results"] = df

        status.success(
            f"Completed: {len(df)} stocks"
        )

    except Exception as e:

        st.error(
            f"Scanner Error: {e}"
        )


# ==================================================
# SCANNER RESULTS
# ==================================================

if "v33_results" in st.session_state:

    df = st.session_state[
        "v33_results"
    ].copy()

    st.divider()

    st.header("📊 SCANNER SUMMARY")

    total = len(df)

    buy = int((df["Signal"] == "BUY").sum())

    sell = int((df["Signal"] == "SELL").sum())

    wait = int((df["Signal"] == "WAIT").sum())

    fresh = int((df["Data Status"] == "FRESH").sum())

    delayed = int((df["Data Status"] == "DELAYED").sum())

    stale = int((df["Data Status"] == "STALE").sum())

    a, b, c = st.columns(3)

    a.metric("TOTAL STOCKS", total)
    b.metric("BUY", buy)
    c.metric("SELL", sell)

    d, e, f = st.columns(3)

    d.metric("WAIT", wait)
    e.metric("FRESH", fresh)
    f.metric("STALE", stale)

    st.caption(
        f"DELAYED DATA: {delayed}"
    )

    st.subheader("📋 STOCK RESULTS")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ DOWNLOAD V3.3 SCANNER CSV",
        df.to_csv(index=False).encode("utf-8-sig"),
        "nifty200_v33_results.csv",
        "text/csv",
        use_container_width=True
    )


# ==================================================
# NSE AUTO DATA SECTION
# ==================================================

st.divider()

st.header("🇮🇳 NSE AUTO DATA ENGINE")

st.caption(
    "Official NSE CM UDiFF Daily Bhavcopy"
)

if st.button(
    "🔄 FETCH LATEST NSE DATA",
    use_container_width=True
):

    try:

        with st.spinner(
            "Connecting to NSE and downloading Bhavcopy..."
        ):

            nse_raw, source_url = fetch_nse_data()

            symbols = load_symbols()

            nse_filtered = filter_nse_stocks(
                nse_raw,
                symbols
            )

            st.session_state["v33_nse_data"] = nse_filtered

            st.session_state["v33_nse_url"] = source_url

            st.session_state["v33_nse_time"] = (
                datetime.now(IST).strftime(
                    "%d-%m-%Y %H:%M:%S"
                )
            )

        st.success(
            f"NSE Data Loaded: {len(nse_filtered)} stocks"
        )

    except Exception as e:

        st.error(
            f"NSE Auto Fetch Failed: {e}"
        )

        st.info(
            "Use the manual NSE CSV upload below if "
            "the NSE website blocks automatic access."
        )


# ==================================================
# MANUAL CSV FALLBACK
# ==================================================

st.subheader("📂 MANUAL NSE CSV FALLBACK")

uploaded = st.file_uploader(
    "Upload NSE CM UDiFF CSV",
    type=["csv"],
    key="v33_manual_nse"
)

if uploaded is not None:

    try:

        manual = load_manual_nse(uploaded)

        symbols = load_symbols()

        filtered = filter_nse_stocks(
            manual,
            symbols
        )

        st.session_state["v33_nse_data"] = filtered

        st.session_state["v33_nse_time"] = (
            datetime.now(IST).strftime(
                "%d-%m-%Y %H:%M:%S"
            )
        )

        st.success(
            f"Manual NSE data loaded: {len(filtered)} stocks"
        )

    except Exception as e:

        st.error(
            f"CSV Error: {e}"
        )


# ==================================================
# NSE DATA DISPLAY
# ==================================================

if "v33_nse_data" in st.session_state:

    nse_df = st.session_state[
        "v33_nse_data"
    ].copy()

    st.divider()

    st.subheader("📄 NSE DAILY BHAVCOPY")

    st.metric(
        "NSE NIFTY 200 MATCHED STOCKS",
        len(nse_df)
    )

    st.write(
        "Fetch Time:",
        st.session_state.get(
            "v33_nse_time",
            "Unavailable"
        )
    )

    st.dataframe(
        nse_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown(
        "[Open NSE Official Reports](https://www.nseindia.com/all-reports)"
    )

    # ==========================================
    # YAHOO VS NSE COMPARISON
    # ==========================================

    if "v33_results" in st.session_state:

        comparison = compare_yahoo_nse(
            st.session_state["v33_results"],
            nse_df
        )

        st.divider()

        st.subheader(
            "📊 YAHOO vs NSE DAILY REFERENCE"
        )

        matched = int(
            comparison["NSE Match"].sum()
        )

        unmatched = (
            len(comparison) - matched
        )

        a, b = st.columns(2)

        a.metric("NSE MATCHED", matched)

        b.metric("NOT MATCHED", unmatched)

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ DOWNLOAD NSE VALIDATION CSV",
            comparison.to_csv(
                index=False
            ).encode("utf-8-sig"),
            "nse_v33_validation.csv",
            "text/csv",
            use_container_width=True
        )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "NIFTY 200 AI SCANNER V3.3 | "
    "Yahoo Finance + NSE Official Daily Reference"
)

st.caption(
    "NSE daily closing prices are reference data. "
    "They are not intraday live-price validation."
)

st.caption(
    "Technical screening only. "
    "Signals are not guaranteed trading recommendations."
)
