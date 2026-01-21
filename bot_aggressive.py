import yfinance as yf
import pandas as pd
import ta
import time
from datetime import datetime

symbol = "BANKNIFTY.NS"   # You can switch to NIFTY50.NS or RELIANCE.NS
interval = "1m"

def get_signal():
    data = yf.download(symbol, interval=interval, period="1d")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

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

    # ----- Revised Buy/Sell logic -----
    # BUY when short EMA crosses above long EMA & RSI below 65
    if (ema9 > ema21) and (rsi < 65) and (price >= vwap or vwap_diff < 0.0005):
        return "BUY 🟢", last

    # SELL when short EMA crosses below long EMA & RSI above 35
    elif (ema9 < ema21) and (rsi > 35) and (price <= vwap or vwap_diff < 0.0005):
        return "SELL 🔴", last

    else:
        return "HOLD ⚪", last


print("🚀 Final Aggressive Bot (Tuned) — Ready for Live Market\n")

while True:
    signal, last = get_signal()
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {signal} | Price: {last['Close']:.2f} | RSI: {last['RSI']:.1f} | ATR: {last['ATR']:.2f}")
    time.sleep(60)  # 1-minute refresh
