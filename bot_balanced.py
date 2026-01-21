import yfinance as yf
import pandas as pd
import ta
import time
from datetime import datetime

# ✅ Using official Yahoo code for Bank Nifty
symbol = "^NSEBANK"
interval = "5m"  # 1m unsupported for indices

def get_signal():
    # Fetch latest Bank Nifty data
    data = yf.download(symbol, interval=interval, period="1d")

    # Yahoo sometimes returns multi-index columns, flatten them
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # Safety: check if data is empty
    if data.empty or len(data) < 20:
        print("⚠️  No data fetched — waiting for next update...")
        return "HOLD ⚪ (No Data)", None

    # Indicators
    data["EMA9"] = data["Close"].ewm(span=9, adjust=False).mean()
    data["EMA21"] = data["Close"].ewm(span=21, adjust=False).mean()
    data["RSI"] = ta.momentum.RSIIndicator(data["Close"], window=14).rsi()
    data["ATR"] = ta.volatility.AverageTrueRange(
        data["High"], data["Low"], data["Close"], window=14
    ).average_true_range()

    # VWAP
    data["VWAP"] = (data["Volume"] * (data["High"] + data["Low"] + data["Close"]) / 3).cumsum() / data["Volume"].cumsum()

    last = data.iloc[-1]
    price, rsi, atr, ema9, ema21, vwap = (
        last["Close"], last["RSI"], last["ATR"], last["EMA9"], last["EMA21"], last["VWAP"]
    )

    # Filters
    volatility_ok = atr > 0.1 * price / 100
    trend_strength_ok = abs(ema9 - ema21) > 0.01 * price / 100
    vwap_diff = abs(price - vwap) / price

    if not (volatility_ok and trend_strength_ok):
        return "HOLD ⚪ (Risk Filter Active)", last

    # ----- Aggressive BUY / SELL logic -----
    if (ema9 > ema21) and (rsi < 65) and (price >= vwap or vwap_diff < 0.0005):
        sl = round(price * 0.997, 2)   # Stop-loss = -0.3%
        tp = round(price * 1.003, 2)   # Target = +0.3%
        return f"BUY 🟢 | SL ₹{sl} | TP ₹{tp}", last

    elif (ema9 < ema21) and (rsi > 35) and (price <= vwap or vwap_diff < 0.0005):
        sl = round(price * 1.003, 2)
        tp = round(price * 0.997, 2)
        return f"SELL 🔴 | SL ₹{sl} | TP ₹{tp}", last

    else:
        return "HOLD ⚪", last


print("🚀 Aggressive Bot (Bank Nifty, 5-min) — Tuned for Real Signals\n")

while True:
    signal, last = get_signal()
    if last is not None:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {signal} | Price: {last['Close']:.2f} | RSI: {last['RSI']:.1f} | ATR: {last['ATR']:.2f}")
        print("-" * 70)
    time.sleep(300)  # Refresh every 5 minutes
