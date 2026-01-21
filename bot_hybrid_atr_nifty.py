import yfinance as yf
import pandas as pd
import ta
import time
from datetime import datetime
import os

# -----------------------------
# CONFIG
# -----------------------------
symbol = "^NSEI"          # NIFTY 50 INDEX
interval = "2m"           # Yahoo supports 1m, 2m, 5m etc
log_file = "nifty_hybrid_log.csv"

current_position = "NONE"  # NONE / BUY / SELL
entry_price = None
SL = None
TP = None

# -----------------------------
# CSV SETUP
# -----------------------------
if not os.path.exists(log_file):
    pd.DataFrame(columns=[
        "Time", "Price", "RSI", "ATR", "EMA9", "EMA21",
        "Signal", "Position", "EntryPrice", "SL", "TP"
    ]).to_csv(log_file, index=False)


# -----------------------------
# MAIN SIGNAL GENERATOR
# -----------------------------
def get_signal():
    global current_position, entry_price, SL, TP

    data = yf.download(symbol, interval=interval, period="1d", progress=False)

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    if data.empty or len(data) < 20:
        return "HOLD ⚪ (No Data)", None

    # -----------------------------------
    # INDICATORS
    # -----------------------------------
    data["EMA9"] = data["Close"].ewm(span=9, adjust=False).mean()
    data["EMA21"] = data["Close"].ewm(span=21, adjust=False).mean()
    data["RSI"] = ta.momentum.RSIIndicator(data["Close"], window=14).rsi()
    data["ATR"] = ta.volatility.AverageTrueRange(
        data["High"], data["Low"], data["Close"], window=14
    ).average_true_range()

    last = data.iloc[-1]
    prev = data.iloc[-2]

    price = last["Close"]
    rsi = last["RSI"]
    atr = last["ATR"]
    ema9 = last["EMA9"]
    ema21 = last["EMA21"]

    # -----------------------------------
    # Derived filters (NEW / tightened)
    # -----------------------------------
    # 1) ATR volatility gate (relative to price) - skip if too calm
    #    threshold ~ 0.025% of price (tuned for NIFTY)
    volatility_ok = atr > 0.00025 * price

    # 2) EMA trend strength: require a minimum distance or ATR-relative threshold
    ema_diff = abs(ema9 - ema21)
    ema_strength_threshold = max(0.0002 * price, 0.2 * atr)  # min of 0.02% price OR 0.2*ATR
    ema_strong = ema_diff > ema_strength_threshold

    # 3) RSI protective bands (avoid extreme zones)
    #    BUY only when RSI in [45, 58], SELL only when RSI in [42, 60]
    #    (these are conservative bounds to avoid top/bottom entries)
    buy_rsi_ok = (rsi >= 45) and (rsi <= 58)
    sell_rsi_ok = (rsi >= 42) and (rsi <= 60)

    # 4) Confirmation candle
    confirmation_green = (last["Close"] > ema9) and (last["Close"] > last["Open"])
    confirmation_red = (last["Close"] < ema9) and (last["Close"] < last["Open"])

    # -----------------------------------
    # ATR Based SL / TP (Option B preserved)
    # SL = 1.5 × ATR
    # TP = 2.5 × ATR
    # -----------------------------------
    atr_SL = round(1.5 * atr, 2)
    atr_TP = round(2.5 * atr, 2)

    # -----------------------------------
    # EXIT CONDITIONS (if in trade) - tightened reversal detection
    # -----------------------------------
    # Reversal exit requires both EMA trend flip *and* meaningful EMA difference (not tiny jitter)
    reversal_threshold = max(0.00015 * price, 0.15 * atr)  # dynamic tiny threshold

    if current_position == "BUY":
        # SL / TP checks (unchanged)
        if price <= SL:
            current_position = "NONE"
            return f"EXIT BUY ❌ | SL HIT", last
        if price >= TP:
            current_position = "NONE"
            return f"EXIT BUY ✅ | TP HIT", last

        # Reversal: require EMA9 < EMA21 AND RSI falling AND EMA separation > reversal_threshold
        if (ema9 < ema21) and (rsi < prev["RSI"]) and ((ema21 - ema9) > reversal_threshold):
            current_position = "NONE"
            return f"EXIT BUY (Reversal)", last

        return f"HOLD BUY 🟢 | SL {SL} | TP {TP}", last

    if current_position == "SELL":
        if price >= SL:
            current_position = "NONE"
            return f"EXIT SELL ❌ | SL HIT", last
        if price <= TP:
            current_position = "NONE"
            return f"EXIT SELL ✅ | TP HIT", last

        # Reversal for sell: require EMA9 > EMA21 AND RSI rising AND EMA separation > reversal_threshold
        if (ema9 > ema21) and (rsi > prev["RSI"]) and ((ema9 - ema21) > reversal_threshold):
            current_position = "NONE"
            return f"EXIT SELL (Reversal)", last

        return f"HOLD SELL 🔴 | SL {SL} | TP {TP}", last

    # -----------------------------------
    # ENTRY SIGNALS (only if NO open trade)
    # -----------------------------------
    if current_position == "NONE":
        # require volatility and EMA strength as gate
        if not volatility_ok or not ema_strong:
            return "HOLD ⚪ (Filter Active)", last

        # BUY SETUP: EMA bull, RSI in safe buy range, confirmation candle
        if (ema9 > ema21) and buy_rsi_ok and confirmation_green:
            current_position = "BUY"
            entry_price = price
            SL = round(price - atr_SL, 2)
            TP = round(price + atr_TP, 2)
            return f"BUY 🟢 | Entry {entry_price} | SL {SL} | TP {TP}", last

        # SELL SETUP: EMA bear, RSI in safe sell range, confirmation candle
        if (ema9 < ema21) and sell_rsi_ok and confirmation_red:
            current_position = "SELL"
            entry_price = price
            SL = round(price + atr_SL, 2)
            TP = round(price - atr_TP, 2)
            return f"SELL 🔴 | Entry {entry_price} | SL {SL} | TP {TP}", last

    return "HOLD ⚪", last


# -----------------------------------
# LIVE LOOP (Every 3 Minutes)
# -----------------------------------
print("🚀 HYBRID ATR BOT — NIFTY 50 — LIVE (VWAP removed, tightened filters)\n")

while True:
    signal, last = get_signal()
    if last is not None:

        print(f"🕒 {datetime.now().strftime('%H:%M:%S')}")
        print(f"Price: {last['Close']:.2f}")
        print(f"RSI: {last['RSI']:.2f}")
        print(f"ATR: {last['ATR']:.2f}")
        print(f"EMA9: {last['EMA9']:.2f} | EMA21: {last['EMA21']:.2f}")
        print(f"Signal: {signal}")
        print("-" * 80)

        # Log to CSV
        pd.DataFrame([{
            "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Price": last["Close"],
            "RSI": last["RSI"],
            "ATR": last["ATR"],
            "EMA9": last["EMA9"],
            "EMA21": last["EMA21"],
            "Signal": signal,
            "Position": current_position,
            "EntryPrice": entry_price,
            "SL": SL,
            "TP": TP
        }]).to_csv(log_file, mode="a", header=False, index=False)

    time.sleep(120)  # 3 minutes
