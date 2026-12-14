import pandas as pd


def load_nse_bhavcopy(uploaded_file):

    if uploaded_file is None:
        return None

    try:
        df = pd.read_csv(uploaded_file)

        df.columns = [
            str(c).strip().upper()
            for c in df.columns
        ]

        symbol_col = next(
            (c for c in ["TCKR_SYMB", "SYMBOL"]
             if c in df.columns),
            None
        )

        close_col = next(
            (c for c in ["CLSPRIC", "CLOSE", "CLOSE_PRICE"]
             if c in df.columns),
            None
        )

        volume_col = next(
            (c for c in ["TOTTRDQTY", "TTL_TRD_QNTY",
                         "VOLUME"]
             if c in df.columns),
            None
        )

        if not symbol_col or not close_col:
            raise ValueError(
                "NSE Symbol / Close columns not found"
            )

        result = pd.DataFrame()

        result["Stock"] = df[symbol_col].astype(str)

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
            result["NSE Volume"] = None

        return result.dropna(
            subset=["NSE Close"]
        )

    except Exception as e:

        raise ValueError(
            f"NSE CSV Error: {e}"
        )


def compare_nse_yahoo(
    yahoo_df,
    nse_df
):

    if yahoo_df is None or nse_df is None:
        return None

    result = yahoo_df.merge(
        nse_df,
        on="Stock",
        how="left"
    )

    if "Price" in result.columns:

        result["Close Difference %"] = (
            (
                result["Price"]
                - result["NSE Close"]
            )
            / result["NSE Close"]
        ) * 100

    return result
