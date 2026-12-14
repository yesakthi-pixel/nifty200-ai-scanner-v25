
# ======================================
# SIGNAL FILTER
# ======================================

st.divider()

st.header("🎯 ACTIONABLE STOCKS")

# Default: BUY + SELL only
selected_signal = st.selectbox(
    "Select Signal",
    [
        "BUY + SELL",
        "ALL",
        "BUY",
        "SELL",
        "WAIT"
    ],
    index=0
)

selected_freshness = st.selectbox(
    "Select Data Status",
    [
        "ALL",
        "FRESH",
        "DELAYED",
        "STALE",
        "MARKET CLOSED"
    ]
)

filtered = df.copy()

if selected_signal == "BUY + SELL":

    filtered = filtered[
        filtered["Signal"].isin(["BUY", "SELL"])
    ]

elif selected_signal != "ALL":

    filtered = filtered[
        filtered["Signal"] == selected_signal
    ]

if selected_freshness != "ALL":

    filtered = filtered[
        filtered["Data Status"] == selected_freshness
    ]


# ======================================
# STOCK RESULTS
# ======================================

st.divider()

st.header("📋 ACTIONABLE STOCK RESULTS")

st.caption(
    f"Showing {len(filtered)} actionable stocks"
)

st.dataframe(
    filtered,
    use_container_width=True,
    hide_index=True
)
