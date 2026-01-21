import yfinance as yf
import pandas as pd
import ta
import time
from datetime import datetime

def get_signal(symbol="^NSEBANK"):
    data = yf.download(symbol, interval="5m", period="1d")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data["EMA9"] = data["Close"].ewm(span=9, adjust=False).mean()
    data["EMA21"] = data["Close"].ewm(span=21, adjust=False).mean()
    data["RSI"] = ta.momentum.RSIIndicator(data["Close"], window=14).rsi()
    data["ATR"] = ta.volatility.AverageTrueRange(data["High"], data["Low"], data["Close"], 14).average_true_range()
    data["AvgVol"] = data["Volume"].rolling(10).mean()
    data["VWAP"] = (data["Volume"] * (data["High"] + data["Low"] + data["Close"]) / 3).cumsum() / data["Volume"].cumsum()
    last = data.iloc[-1]

    volatility_ok = last["ATR"] > 0.1 * last["Close"] / 100      # Strict
    volume_ok = last["Volume"] > 0.7 * last["AvgVol"]
    trend_ok = abs(last["EMA9"] - last["EMA21"]) > 0.05 * last["Close"] / 100

    if not (volatility_ok and volume_ok and trend_ok):
        return "HOLD ⚪ (Risk Filter Active)", last

    if (last["EMA9"] > last["EMA21"]) and (last["RSI"] < 60) and (last["Close"] > last["VWAP"]):
        return "BUY 🟢", last
    elif (last["EMA9"] < last["EMA21"]) and (last["RSI"] > 40) and (last["Close"] < last["VWAP"]):
        return "SELL 🔴", last
    else:
        return "HOLD ⚪", last


print("🚀 Conservative Bot Started...\n")
while True:
    t = datetime.now().strftime("%H:%M:%S")
    sig, last = get_signal("^NSEBANK")
    print(f"[{t}] {sig} | Price: {round(last['Close'],2)} | RSI {round(last['RSI'],1)} | ATR {round(last['ATR'],2)}")
    time.sleep(300)
