
import re
import io
import zipfile
import requests
import pandas as pd

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from urllib.parse import urljoin


# ==========================================
# NSE V3.3 AUTO DATA ENGINE
# ==========================================

IST = ZoneInfo("Asia/Kolkata")

NSE_REPORT_URL = "https://www.nseindia.com/all-reports/"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/"
}


# ==========================================
# CREATE NSE SESSION
# ==========================================

def create_nse_session():

    session = requests.Session()
    session.headers.update(HEADERS)

    # Establish cookies first
    session.get(
        "https://www.nseindia.com/",
        timeout=20
    )

    return session


# ==========================================
# FIND BHAVCOPY URL ON NSE REPORT PAGE
# ==========================================

def discover_bhavcopy_url(session):

    response = session.get(
        NSE_REPORT_URL,
        timeout=25
    )

    response.raise_for_status()

    html = response.text

    # Look for current UDiFF ZIP filename
    matches = re.findall(
        r"""["']([^"']*BhavCopy_NSE_CM_[^"']*\.csv\.zip)["']""",
        html,
        flags=re.IGNORECASE
    )

    for link in matches:

        url = urljoin(
            NSE_REPORT_URL,
            link
        )

        if url.startswith("https://"):
            return url

    # Fallback: try date-based official archive paths.
    # NSE may retain reports for previous trading days.
    today = datetime.now(IST).date()

    for days_back in range(0, 11):

        report_date = today - timedelta(days=days_back)

        if report_date.weekday() >= 5:
            continue

        date_text = report_date.strftime("%Y%m%d")

        filename = (
            "BhavCopy_NSE_CM_0_0_0_"
            f"{date_text}_F_0000.csv.zip"
        )

        candidates = [
            "https://nsearchives.nseindia.com/content/cm/"
            + filename,

            "https://archives.nseindia.com/content/cm/"
            + filename
        ]

        for url in candidates:

            try:

                check = session.get(
                    url,
                    timeout=15,
                    stream=True
                )

                content_type = check.headers.get(
                    "Content-Type", ""
                ).lower()

                valid = (
                    check.status_code == 200
                    and (
                        "zip" in content_type
                        or check.headers.get(
                            "Content-Length", "0"
                        ).isdigit()
                    )
                )

                check.close()

                if valid:
                    return url

            except requests.RequestException:
                continue

    raise RuntimeError(
        "NSE UDiFF Bhavcopy URL not found. "
        "NSE may be blocking the request or "
        "the report may not yet be published."
    )


# ==========================================
# DOWNLOAD NSE ZIP
# ==========================================

def download_bhavcopy(session, url):

    response = session.get(
        url,
        timeout=40
    )

    response.raise_for_status()

    content = response.content

    if not zipfile.is_zipfile(io.BytesIO(content)):
        raise ValueError(
            "Downloaded NSE file is not a valid ZIP."
        )

    return content


# ==========================================
# READ CSV FROM ZIP
# ==========================================

def read_bhavcopy_zip(zip_content):

    with zipfile.ZipFile(
        io.BytesIO(zip_content)
    ) as archive:

        csv_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if not csv_files:
            raise ValueError(
                "No CSV file found inside NSE ZIP."
            )

        with archive.open(csv_files[0]) as file:

            df = pd.read_csv(
                file,
                low_memory=False
            )

    df.columns = [
        str(col).strip().upper()
        for col in df.columns
    ]

    return df


# ==========================================
# NORMALIZE UDIFF COLUMNS
# ==========================================

def normalize_bhavcopy(df):

    df = df.copy()

    column_aliases = {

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

        "CLOSE": [
            "CLSPRIC",
            "CLS_PRC",
            "CLOSE"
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
            "TRADINGDATE",
            "TRADE_DATE"
        ]
    }

    rename_map = {}

    for standard_name, aliases in column_aliases.items():

        for alias in aliases:

            if alias in df.columns:

                rename_map[alias] = standard_name
                break

    df = df.rename(
        columns=rename_map
    )

    required = [
        "SYMBOL",
        "CLOSE"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"UDiFF required columns missing: {missing}. "
            f"Received columns: {list(df.columns)}"
        )

    # Keep equity series when available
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

    numeric_columns = [
        "OPEN",
        "HIGH",
        "LOW",
        "CLOSE",
        "VOLUME"
    ]

    for col in numeric_columns:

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

    return df


# ==========================================
# AUTO FETCH LATEST NSE BHAVCOPY
# ==========================================

def fetch_latest_nse_bhavcopy():

    session = create_nse_session()

    url = discover_bhavcopy_url(session)

    zip_content = download_bhavcopy(
        session,
        url
    )

    raw_df = read_bhavcopy_zip(
        zip_content
    )

    df = normalize_bhavcopy(
        raw_df
    )

    if df.empty:
        raise ValueError(
            "NSE Bhavcopy has no EQ records."
        )

    df["SYMBOL"] = (
        df["SYMBOL"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    df = df.dropna(
        subset=["CLOSE"]
    )

    df = df.drop_duplicates(
        subset=["SYMBOL"],
        keep="last"
    )

    df.attrs["source_url"] = url

    df.attrs["fetched_at"] = (
        datetime.now(IST).strftime(
            "%d-%m-%Y %H:%M:%S"
        )
    )

    return df


# ==========================================
# FILTER NIFTY 200
# ==========================================

def filter_nifty200(nse_df, symbols):

    if nse_df is None or nse_df.empty:
        return pd.DataFrame()

    nifty_symbols = {
        str(symbol)
        .replace(".NS", "")
        .strip()
        .upper()
        for symbol in symbols
    }

    result = nse_df[
        nse_df["SYMBOL"].isin(nifty_symbols)
    ].copy()

    result = result.rename(
        columns={
            "SYMBOL": "Stock",
            "CLOSE": "NSE Close",
            "OPEN": "NSE Open",
            "HIGH": "NSE High",
            "LOW": "NSE Low",
            "VOLUME": "NSE Volume",
            "DATE": "NSE Date"
        }
    )

    return result.reset_index(
        drop=True
    )


# ==========================================
# YAHOO VS NSE VALIDATION
# ==========================================

def compare_nse_yahoo(yahoo_df, nse_df):

    if yahoo_df is None or nse_df is None:
        return None

    yahoo = yahoo_df.copy()
    nse = nse_df.copy()

    yahoo["Stock"] = (
        yahoo["Stock"]
        .astype(str)
        .str.replace(".NS", "", regex=False)
        .str.strip()
        .str.upper()
    )

    nse["Stock"] = (
        nse["Stock"]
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

    result["Close Difference %"] = (
        (
            result["Price"] - result["NSE Close"]
        )
        / result["NSE Close"].replace(0, float("nan"))
    ) * 100

    result["Validation Status"] = "UNMATCHED"

    matched = result["NSE Match"]

    # Daily NSE close and intraday Yahoo last price
    # are not directly equivalent during market hours.
    result.loc[
        matched,
        "Validation Status"
    ] = "REFERENCE AVAILABLE"

    return result
  
