import yfinance as yf
import pandas as pd
import numpy as np
import time
import pickle
from datetime import datetime

# ===============================
#  LOAD TRAINED NIFTY MODEL
# ===============================
MODEL_PATH = "nifty50_xgb_hybrid_3class.pkl"
model = pickle.load(open(MODEL_PATH, "rb"))
print(f"✅ Loaded model: {MODEL_PATH}")

# ===============================
#  INDICATOR FUNCTIONS
# ===============================
def compute_rsi(series, period=14):
    delta = series.diff()
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    avg_gain = pd.Series(gain).rolling(period).mean()
    avg_loss = pd.Series(loss).rolling(period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def compute_atr(df, period=14):
    high_low = df["High"] - df["Low"]
    high_close = np.abs(df["High"] - df["Close"].shift())
    low_close = np.abs(df["Low"] - df["Close"].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = ranges.max(axis=1)
    return true_range.rolling(period).mean()


def compute_indicators(df):
    df["EMA_9"] = df["Close"].ewm(span=9).mean()
    df["EMA_21"] = df["Close"].ewm(span=21).mean()

    df["RSI_14"] = compute_rsi(df["Close"], 14)
    df["ATR_14"] = compute_atr(df)

    # MACD
    df["MACD"] = df["Close"].ewm(span=12).mean() - df["Close"].ewm(span=26).mean()
    df["MACD_Signal"] = df["MACD"].ewm(span=9).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    # Candle features
    df["Body"] = df["Close"] - df["Open"]
    df["Range"] = df["High"] - df["Low"]
    df["UpperWick"] = df["High"] - df[["Close", "Open"]].max(axis=1)
    df["LowerWick"] = df[["Close", "Open"]].min(axis=1) - df["Low"]

    # Slopes
    df["EMA9_Slope"] = df["EMA_9"].diff()
    df["EMA21_Slope"] = df["EMA_21"].diff()
    df["MACD_Slope"] = df["MACD_Hist"].diff()

    # Patterns
    df["BullishEngulfing"] = (
        (df["Body"] > 0) &
        (df["Body"].shift(1) < 0) &
        (df["Open"] < df["Close"].shift(1)) &
        (df["Close"] > df["Open"].shift(1))
    ).astype(int)

    df["BearishEngulfing"] = (
        (df["Body"] < 0) &
        (df["Body"].shift(1) > 0) &
        (df["Open"] > df["Close"].shift(1)) &
        (df["Close"] < df["Open"].shift(1))
    ).astype(int)

    df["Return"] = df["Close"].pct_change()
    return df


# ===============================
# FEATURES USED IN TRAINING
# ===============================
FEATURES = [
    "Close", "High", "Low", "Open", "Volume",
    "EMA_9", "EMA_21", "RSI_14", "ATR_14",
    "MACD", "MACD_Signal", "MACD_Hist",
    "Body", "Range", "UpperWick", "LowerWick",
    "EMA9_Slope", "EMA21_Slope", "MACD_Slope",
    "BullishEngulfing", "BearishEngulfing",
    "Return"
]

# ===============================
#  LIVE STATE
# ===============================
last_state = "FLAT"
entry_price = None
sl = None
tp = None


def fetch_and_predict():
    global last_state, entry_price, sl, tp

    df = yf.download(
    "^NSEI",
    interval="5m",
    period="2d",
    auto_adjust=False,
    progress=False,
    threads=False)

# 🚨 SAFETY CHECK
    if df is None or df.empty:
         print("⚠️ Data fetch failed or empty. Retrying next cycle...")
         return



    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    df = df.reset_index()
    df = compute_indicators(df)
    df = df.dropna()

    latest = df.iloc[-1]
    X_live = latest[FEATURES].values.reshape(1, -1)

    proba = model.predict_proba(X_live)[0]

    price = float(latest["Close"])
    body = float(latest["Body"])
    atr = float(latest["ATR_14"])

    print("\n----------------------------------")
    print(f"🕒 {datetime.now().strftime('%H:%M:%S')}")
    print(f"NIFTY Price: {price:.2f}")
    print(f"ML → DOWN={proba[0]:.2f}, FLAT={proba[1]:.2f}, UP={proba[2]:.2f}")
    print(f"Body={body:.2f} | ATR={atr:.2f}")

    # ===============================
    # DECISION LOGIC (NIFTY-TUNED)
    # ===============================
    up_thresh = 0.55
    down_thresh = 0.55
    reversal_thresh = 0.60

    if last_state == "FLAT":
        if proba[2] > up_thresh and body > 0:
            last_state = "BUY"
            entry_price = price
            sl = round(price - atr * 1.5, 2)
            tp = round(price + atr * 2.0, 2)
            print(f"🟢 BUY | Entry={entry_price} | SL={sl} | TP={tp}")

        elif proba[0] > down_thresh and body < 0:
            last_state = "SELL"
            entry_price = price
            sl = round(price + atr * 1.5, 2)
            tp = round(price - atr * 2.0, 2)
            print(f"🔴 SELL | Entry={entry_price} | SL={sl} | TP={tp}")

        else:
            print("⚪ HOLD")

    elif last_state == "BUY":
        if price <= sl:
            print("❌ EXIT BUY — SL HIT")
            last_state = "FLAT"
        elif price >= tp:
            print("🎯 EXIT BUY — TARGET HIT")
            last_state = "FLAT"
        elif proba[0] > reversal_thresh:
            print("🔄 EXIT BUY — REVERSAL")
            last_state = "FLAT"
        else:
            print(f"🟢 HOLD BUY | SL={sl} | TP={tp}")

    elif last_state == "SELL":
        if price >= sl:
            print("❌ EXIT SELL — SL HIT")
            last_state = "FLAT"
        elif price <= tp:
            print("🎯 EXIT SELL — TARGET HIT")
            last_state = "FLAT"
        elif proba[2] > reversal_thresh:
            print("🔄 EXIT SELL — REVERSAL")
            last_state = "FLAT"
        else:
            print(f"🔴 HOLD SELL | SL={sl} | TP={tp}")

    print("----------------------------------\n")


# ===============================
#  LOOP
# ===============================
print("🚀 NIFTY 50 SCALPING MODE STARTED (5m)")

while True:
    try:
        fetch_and_predict()
        time.sleep(300)
    except KeyboardInterrupt:
        print("⛔ Bot stopped.")
        break 

