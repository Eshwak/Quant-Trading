import yfinance as yf
import pandas as pd
import ta
import time
from datetime import datetime

# --- Parameters ---
symbol = "RELIANCE.NS"
interval = "5m"          # signal timeframe
stop_loss_pct = 0.3      # 0.3% stop loss
target_pct = 0.6         # 0.6% target

def get_data(symbol):
    data = yf.download(symbol, interval=interval, period="1d")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data

def generate_signal(data):
    data["EMA9"] = data["Close"].ewm(span=9, adjust=False).mean()
    data["EMA21"] = data["Close"].ewm(span=21, adjust=False).mean()
    data["RSI"] = ta.momentum.RSIIndicator(data["Close"], window=14).rsi()
    data["VWAP"] = (data["Volume"] * (data["High"] + data["Low"] + data["Close"]) / 3).cumsum() / data["Volume"].cumsum()
    
    last = data.iloc[-1]
    if (last["EMA9"] > last["EMA21"]) and (last["RSI"] < 60) and (last["Close"] > last["VWAP"]):
        return "BUY", last["Close"]
    elif (last["EMA9"] < last["EMA21"]) and (last["RSI"] > 40) and (last["Close"] < last["VWAP"]):
        return "SELL", last["Close"]
    else:
        return "HOLD", last["Close"]

# --- Trading State ---
position = None
entry_price = 0.0
stop_loss = 0.0
target = 0.0

print("🚀 Starting Live Execution Bot (with SL & TP)...\n")

while True:
    data = get_data(symbol)
    signal, price = generate_signal(data)
    current_time = datetime.now().strftime("%H:%M:%S")

    if position is None:
        if signal == "BUY":
            position = "LONG"
            entry_price = price
            stop_loss = entry_price * (1 - stop_loss_pct / 100)
            target = entry_price * (1 + target_pct / 100)
            print(f"[{current_time}] 🟢 BUY at ₹{entry_price:.2f} | SL: ₹{stop_loss:.2f} | Target: ₹{target:.2f}")
        elif signal == "SELL":
            position = "SHORT"
            entry_price = price
            stop_loss = entry_price * (1 + stop_loss_pct / 100)
            target = entry_price * (1 - target_pct / 100)
            print(f"[{current_time}] 🔴 SELL at ₹{entry_price:.2f} | SL: ₹{stop_loss:.2f} | Target: ₹{target:.2f}")
        else:
            print(f"[{current_time}] ⚪ No Trade | Price ₹{price:.2f}")
    else:
        # Monitor trade
        live_price = price  # latest close (simulate tick data)
        if position == "LONG":
            if live_price <= stop_loss:
                print(f"[{current_time}] ❌ Stop Loss Hit! Exiting LONG at ₹{live_price:.2f}")
                position = None
            elif live_price >= target:
                print(f"[{current_time}] ✅ Target Hit! Exiting LONG at ₹{live_price:.2f}")
                position = None
        elif position == "SHORT":
            if live_price >= stop_loss:
                print(f"[{current_time}] ❌ Stop Loss Hit! Exiting SHORT at ₹{live_price:.2f}")
                position = None
            elif live_price <= target:
                print(f"[{current_time}] ✅ Target Hit! Exiting SHORT at ₹{live_price:.2f}")
                position = None
        else:
            print(f"[{current_time}] Holding {position} | Live Price ₹{live_price:.2f}")

    time.sleep(300)  # wait for 5 minutes
