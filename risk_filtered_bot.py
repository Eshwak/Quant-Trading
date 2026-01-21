import yfinance as yf
import pandas as pd
import ta
import time
from datetime import datetime

# ==========================================================
#  NIFTY 50  Risk-Filtered  Signal  Bot
# ==========================================================

def get_signal(stock_symbol="^NSEI"):
    """Fetch data, compute indicators, apply filters, and return signal."""
    data = yf.download(stock_symbol, interval="5m", period="1d")

    # Some Yahoo symbols return multi-level columns — flatten if needed
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # ---------- Technical Indicators ----------
    data["EMA9"]  = data["Close"].ewm(span=9,  adjust=False).mean()
    data["EMA21"] = data["Close"].ewm(span=21, adjust=False).mean()
    data["RSI"]   = ta.momentum.RSIIndicator(data["Close"], window=14).rsi()
    data["ATR"]   = ta.volatility.AverageTrueRange(
        data["High"], data["Low"], data["Close"], window=14
    ).average_true_range()

    # ---------- VWAP & Volume Handling ----------
    if "Volume" in data.columns and data["Volume"].sum() > 0:
        data["AvgVol"] = data["Volume"].rolling(window=10).mean()
        data["VWAP"]   = (
            (data["Volume"] * (data["High"] + data["Low"] + data["Close"]) / 3)
            .cumsum()
            / data["Volume"].cumsum()
        )
    else:
        # Indices sometimes have missing volume — create dummy placeholders
        data["Volume"] = 1
        data["AvgVol"] = 1
        data["VWAP"]   = (data["High"] + data["Low"] + data["Close"]) / 3

    # Use latest candle
    last = data.iloc[-1]

    # ---------- Risk Filters ----------
    volatility_ok     = last["ATR"] > 0.1 * last["Close"] / 100     # ≥ 0.1 %
    volume_ok         = last["Volume"] > 0.7 * last["AvgVol"]       # ≥ 70 % avg vol
    trend_strength_ok = abs(last["EMA9"] - last["EMA21"]) > 0.05 * last["Close"] / 100

    if not (volatility_ok and volume_ok and trend_strength_ok):
        return "HOLD ⚪ (Risk Filter Active)", last

    # ---------- Core Signal Logic ----------
    if (last["EMA9"] > last["EMA21"]) and (last["RSI"] < 60) and (last["Close"] > last["VWAP"]):
        return "BUY 🟢", last
    elif (last["EMA9"] < last["EMA21"]) and (last["RSI"] > 40) and (last["Close"] < last["VWAP"]):
        return "SELL 🔴", last
    else:
        return "HOLD ⚪", last


# ==========================================================
#  Live Monitor Loop
# ==========================================================
print("🚀 Starting  NIFTY 50  Risk-Filtered  Signal  Monitor...\n")

while True:
    current_time = datetime.now().strftime("%H:%M:%S")

    try:
        signal, last = get_signal("^NSEI")

        print(f"⏰ {current_time} | {signal}")
        print(
            f"   NIFTY 50 @ {round(last['Close'],2)}  |  "
            f"RSI {round(last['RSI'],1)}  |  "
            f"ATR {round(last['ATR'],3)}"
        )
        print("-" * 65)

    except Exception as e:
        print(f"[{current_time}] ⚠️  Error fetching data: {e}")

    # Wait 5 minutes before next update
    time.sleep(300)
