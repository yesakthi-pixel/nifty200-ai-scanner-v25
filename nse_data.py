import pandas as pd


# =====================================
# NSE BHAVCOPY LOADER
# =====================================

def load_nse_bhavcopy(uploaded_file):

    if uploaded_file is None:
        return None

    df = pd.read_csv(uploaded_file)

    df.columns = [
        str(col).strip().upper().replace(" ", "_")
        for col in df.columns
    ]

    # NSE column variations
    symbol_options = [
        "TCKR_SYMB",
        "TCKRSYMB",
        "SYMBOL"
    ]

    close_options = [
        "CLSPRIC",
        "CLOSE",
        "CLOSE_PRICE"
    ]

    volume_options = [
        "TTLTRDQTY",
        "TOTTRDQTY",
        "TTL_TRD_QNTY",
        "VOLUME"
    ]

    symbol_col = next(
        (c for c in symbol_options if c in df.columns),
        None
    )

    close_col = next(
        (c for c in close_options if c in df.columns),
        None
    )

    volume_col = next(
        (c for c in volume_options if c in df.columns),
        None
    )

    if symbol_col is None:
        raise ValueError("NSE Symbol column not found")

    if close_col is None:
        raise ValueError("NSE Close Price column not found")

    result = pd.DataFrame()

    result["Stock"] = (
        df[symbol_col]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    result["NSE Close"] = pd.to_numeric(
        df[close_col],
        errors="coerce"
    )

    if volume_col:

        result["NSE Volume"] = pd.to_numeric(
            df[volume_col],
            errors="coerce"
        )

    else:

        result["NSE Volume"] = float("nan")

    return result.dropna(
        subset=["NSE Close"]
    )


# =====================================
# YAHOO VS NSE COMPARISON
# =====================================

def compare_nse_yahoo(yahoo_df, nse_df):

    if yahoo_df is None or nse_df is None:
        return None

    yahoo_df = yahoo_df.copy()
    nse_df = nse_df.copy()

    yahoo_df["Stock"] = (
        yahoo_df["Stock"]
        .astype(str)
        .str.replace(".NS", "", regex=False)
        .str.upper()
        .str.strip()
    )

    nse_df["Stock"] = (
        nse_df["Stock"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    result = yahoo_df.merge(
        nse_df,
        on="Stock",
        how="left"
    )

    result["NSE Match"] = result["NSE Close"].notna()

    result["Close Difference %"] = (
        (result["Price"] - result["NSE Close"])
        / result["NSE Close"].replace(0, float("nan"))
    ) * 100

    result["Volume Difference"] = (
        result["Relative Volume"]
    )

    return result
