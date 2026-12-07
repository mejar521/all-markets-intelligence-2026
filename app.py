import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests
import plotly.graph_objects as go
import gspread
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

st.set_page_config(page_title="All Markets Intelligence 2026", page_icon="📊", layout="wide")

st.title("🌐 ALL MARKETS INTELLIGENCE 2026")
st.caption("Institutional activity research • Educational / Demo mode • No trade execution")

st.warning(
    "यह Research Dashboard है, Trading Signal या किसी Institution की वास्तविक Entry का प्रमाण नहीं। "
    "Volume/price indicators केवल संभावित गतिविधि के संकेत देते हैं।"
)

ASSETS = {
    "Global Indices": {
        "S&P 500": ("yf", "^GSPC"),
        "NASDAQ 100": ("yf", "^NDX"),
        "Dow Jones": ("yf", "^DJI"),
        "NIFTY 50": ("yf", "^NSEI"),
    },
    "Forex": {
        "EUR/USD": ("yf", "EURUSD=X"),
        "GBP/USD": ("yf", "GBPUSD=X"),
        "USD/JPY": ("yf", "JPY=X"),
        "AUD/USD": ("yf", "AUDUSD=X"),
    },
    "Commodities": {
        "Gold Futures": ("yf", "GC=F"),
        "Silver Futures": ("yf", "SI=F"),
        "Crude Oil WTI": ("yf", "CL=F"),
    },
    "Stocks": {
        "Apple": ("yf", "AAPL"),
        "Microsoft": ("yf", "MSFT"),
        "NVIDIA": ("yf", "NVDA"),
    },
    "Crypto": {
        "Bitcoin": ("binance", "BTCUSDT"),
        "Ethereum": ("binance", "ETHUSDT"),
        "Solana": ("binance", "SOLUSDT"),
    },
}

@st.cache_data(ttl=300, show_spinner=False)
def get_yahoo_history(symbol, period, interval):
    df = yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename_axis("Date").reset_index()
    return df

@st.cache_data(ttl=60, show_spinner=False)
def get_binance_klines(symbol, interval, limit):
    url = "https://data-api.binance.vision/api/v3/klines"
    response = requests.get(
        url, params={"symbol": symbol, "interval": interval, "limit": limit},
        timeout=15
    )
    response.raise_for_status()
    rows = response.json()
    cols = ["OpenTime","Open","High","Low","Close","Volume","CloseTime",
            "QuoteVolume","Trades","TakerBuyBase","TakerBuyQuote","Ignore"]
    df = pd.DataFrame(rows, columns=cols)
    df["Date"] = pd.to_datetime(df["OpenTime"], unit="ms", utc=True)
    for c in ["Open","High","Low","Close","Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[["Date","Open","High","Low","Close","Volume"]]

def add_indicators(df):
    if df.empty:
        return df
    d = df.copy()
    for c in ["Open","High","Low","Close","Volume"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["High","Low","Close"]).sort_values("Date")
    d["EMA20"] = d["Close"].ewm(span=20, adjust=False).mean()
    d["EMA50"] = d["Close"].ewm(span=50, adjust=False).mean()
    prev_close = d["Close"].shift(1)
    tr = pd.concat([
        d["High"] - d["Low"],
        (d["High"] - prev_close).abs(),
        (d["Low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    d["ATR14"] = tr.rolling(14).mean()
    d["VolumeAvg20"] = d["Volume"].rolling(20).mean()
    d["RVOL20"] = d["Volume"] / d["VolumeAvg20"].replace(0, np.nan)
    d["PriorHigh20"] = d["High"].rolling(20).max().shift(1)
    d["PriorLow20"] = d["Low"].rolling(20).min().shift(1)
    d["PotentialHighSweep"] = (d["High"] > d["PriorHigh20"]) & (d["Close"] < d["PriorHigh20"])
    d["PotentialLowSweep"] = (d["Low"] < d["PriorLow20"]) & (d["Close"] > d["PriorLow20"])
    return d

def market_bias(row):
    if pd.isna(row.get("EMA50")):
        return "Insufficient history"
    if row["Close"] > row["EMA20"] > row["EMA50"]:
        return "Bullish structure"
    if row["Close"] < row["EMA20"] < row["EMA50"]:
        return "Bearish structure"
    return "Mixed / Neutral"

def get_asset_data(name, source, symbol, period, interval, limit):
    if source == "binance":
        raw = get_binance_klines(symbol, interval, limit)
        source_name = "Binance public spot market data"
    else:
        raw = get_yahoo_history(symbol, period, interval)
        source_name = "Yahoo Finance (provider-specific; coverage varies)"
    if raw.empty:
        return raw, source_name
    return add_indicators(raw), source_name

with st.sidebar:
    st.header("Research Controls")
    category = st.selectbox("Market Category", list(ASSETS.keys()))
    asset = st.selectbox("Asset", list(ASSETS[category].keys()))
    timeframe = st.selectbox("Timeframe", ["1d", "1h", "15m"], index=0)
    period = st.selectbox("Historical Period", ["1mo", "3mo", "6mo", "1y", "2y"], index=3)
    refresh = st.button("Refresh Data")
    st.caption("Data refresh is cached briefly to respect provider limits.")

if refresh:
    st.cache_data.clear()

source, symbol = ASSETS[category][asset]
interval = timeframe
if source == "yf" and timeframe == "15m":
    interval = "15m"
if source == "yf" and timeframe == "1h":
    interval = "1h"

with st.spinner("Fetching public market data..."):
    try:
        df, source_name = get_asset_data(asset, source, symbol, period, interval, 500)
    except Exception as e:
        st.error(f"Data fetch failed: {e}")
        df = pd.DataFrame()
        source_name = "Unavailable"

if df.empty:
    st.info("इस Asset के लिए अभी Data उपलब्ध नहीं है। दूसरा Asset या Timeframe चुनें।")
    st.stop()

last = df.iloc[-1]
bias = market_bias(last)
rvol = last.get("RVOL20", np.nan)
sweep = "No recent sweep flag"
if bool(last.get("PotentialHighSweep", False)):
    sweep = "Potential prior-high sweep (price-based proxy)"
elif bool(last.get("PotentialLowSweep", False)):
    sweep = "Potential prior-low sweep (price-based proxy)"

c1, c2, c3, c4 = st.columns(4)
c1.metric("Latest Close", f"{last['Close']:,.4f}")
c2.metric("Research Bias", bias)
c3.metric("Relative Volume (20)", "N/A" if pd.isna(rvol) else f"{rvol:.2f}x")
c4.metric("ATR (14)", "N/A" if pd.isna(last.get("ATR14")) else f"{last['ATR14']:.4f}")

st.caption(f"Asset: {asset} ({symbol}) | Source: {source_name} | Last candle: {last['Date']}")

tab1, tab2, tab3, tab4 = st.tabs(["Price & Indicators", "Activity Evidence", "Research Scenarios", "Google Sheets"])

with tab1:
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df["Date"], open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name="Price"
    ))
    fig.add_trace(go.Scatter(x=df["Date"], y=df["EMA20"], name="EMA 20"))
    fig.add_trace(go.Scatter(x=df["Date"], y=df["EMA50"], name="EMA 50"))
    fig.update_layout(height=550, xaxis_rangeslider_visible=False, title=f"{asset} — Price Structure")
    st.plotly_chart(fig, use_container_width=True)

    vol = go.Figure()
    vol.add_trace(go.Bar(x=df["Date"], y=df["Volume"], name="Reported Volume"))
    vol.update_layout(height=260, title="Reported Volume (source-specific)")
    st.plotly_chart(vol, use_container_width=True)

with tab2:
    st.subheader("Observable Activity Proxies")
    evidence = [
        ("Price structure", bias),
        ("Relative volume", "Elevated vs 20-period average" if pd.notna(rvol) and rvol >= 1.5 else "Not elevated / unavailable"),
        ("Liquidity proxy", sweep),
        ("ATR(14)", "N/A" if pd.isna(last.get("ATR14")) else f"{last['ATR14']:.4f}"),
        ("Reported volume", "Available" if pd.notna(last.get("Volume")) else "Unavailable"),
    ]
    st.table(pd.DataFrame(evidence, columns=["Evidence Type", "Observation"]))
    st.info(
        "इन संकेतों से किसी बैंक, फंड या बड़े खिलाड़ी की पहचान या वास्तविक Entry सिद्ध नहीं होती। "
        "Forex tick volume, exchange volume और consolidated stock volume अलग-अलग अर्थ रखते हैं।"
    )

with tab3:
    st.subheader("Scenario Research — Not Trade Instructions")
    st.write("**Bullish hypothesis:** Price EMA20 और EMA50 के ऊपर टिके तथा structure मजबूत रहे।")
    st.write("**Bearish hypothesis:** Price EMA20 और EMA50 के नीचे टिके तथा lower-high/lower-low structure बने।")
    st.write("**Neutral hypothesis:** EMA structure mixed हो या price range में रहे।")
    st.write("**Invalidation:** चुना गया scenario तब अमान्य माना जाएगा जब price संबंधित structure को विपरीत दिशा में तोड़ दे।")
    st.write("**Evidence quality:**", "Limited" if source == "yf" else "Exchange-specific")
    st.caption("यह नियम-आधारित शैक्षिक व्याख्या है; probability या guaranteed prediction नहीं।")

with tab4:
    st.subheader("Google Sheets Connection")
    export = df.copy()
    export["Asset"] = asset
    export["Symbol"] = symbol
    export["Source"] = source_name
    export["FetchedAtUTC"] = datetime.now(timezone.utc).isoformat()
    csv = export.to_csv(index=False).encode("utf-8")
    st.download_button("Download analysis CSV", csv, file_name=f"{symbol.replace('=','_')}_research.csv", mime="text/csv")

    if "gcp_service_account" in st.secrets and "spreadsheet_id" in st.secrets:
        if st.button("Append latest research to Google Sheets"):
            try:
                gc = gspread.service_account_from_dict(dict(st.secrets["gcp_service_account"]))
                sh = gc.open_by_key(st.secrets["spreadsheet_id"])
                ws = sh.worksheet("Global Markets")
                payload = export.tail(100).copy()
                payload = payload.replace({np.nan: ""})
                rows = [[str(v) if not isinstance(v, (int, float, bool)) else v for v in row]
                        for row in payload.values.tolist()]
                if not ws.get_all_values():
                    ws.append_row(list(payload.columns), value_input_option="USER_ENTERED")
                ws.append_rows(rows, value_input_option="USER_ENTERED")
                st.success(f"{len(rows)} rows appended to the 'Global Markets' tab.")
            except Exception as e:
                st.error(f"Google Sheets sync failed: {e}")
    else:
        st.info(
            "Automatic Sheets sync is not configured yet. CSV export works now. "
            "To enable sync, configure a Google Cloud service account in Streamlit Secrets "
            "and share the spreadsheet with its service-account email."
        )

st.subheader("Latest Research Rows")
show_cols = ["Date","Open","High","Low","Close","Volume","EMA20","EMA50","ATR14","RVOL20","PotentialHighSweep","PotentialLowSweep"]
st.dataframe(df[show_cols].tail(30), use_container_width=True)

st.caption(
    "Data may be delayed, incomplete, revised, unavailable or subject to provider terms. "
    "No broker connection, order placement, portfolio access or real-money execution is included."
)
