NIFTY 200 AI REVERSAL SCANNER V2.5
=================================

Files:
- app.py            Streamlit application
- requirements.txt  Required Python packages

Run locally:
1. Install Python 3.10+
2. Open terminal in this folder
3. Run: pip install -r requirements.txt
4. Run: streamlit run app.py

Streamlit Community Cloud:
1. Upload app.py and requirements.txt to a GitHub repository.
2. Open https://share.streamlit.io/
3. Sign in with GitHub and choose the repository.
4. Main file path: app.py
5. Deploy.

Important:
- 3-minute candles are resampled from Yahoo Finance 1-minute data.
- 5-minute candles use Yahoo Finance 5-minute data.
- The default list is a starter watchlist, NOT the complete NIFTY 200 constituent list.
- Upload an NSE/NIFTY 200 constituents CSV containing a SYMBOL column to scan the full universe.
- Yahoo Finance is an unofficial data source; data availability and timing are not guaranteed.
- This is a rule-based technical scanner, not financial advice or an automated trading system.
