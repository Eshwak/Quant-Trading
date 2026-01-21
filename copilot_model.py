# ===============================
# bot_nifty_ml_live_improved.py
# ===============================

import yfinance as yf
import pandas as pd
import numpy as np
import time
import pickle
import os
from datetime import datetime

# ===============================
# LOAD TRAINED MODEL
# ===============================
MODEL_PATH = "nifty50_xgb_hybrid_3class_improved.pkl"
model = pickle.load(open(MODEL_PATH, "rb"))
print(f"✅ Loaded model: {MODEL_PATH}")


# ===============================
# INDICATOR FUNCTIONS
# ===============================
def compute_indicators(df):

    # EMA
    df["EMA_9"] = df["Close"].ewm(span=9).mean()
    df["EMA_21"] = df["Close"].ewm(span=21).mean()

    # RSI
    delta = df["Close"].diff()
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    avg_gain = pd.Series(gain).rolling(14).mean()
    avg_loss = pd.Series(loss).rolling(14).mean()
    rs = avg_gain / (avg_loss + 1e-8)
    df["RSI_14"] = 100 - (100 / (1 + rs))

    # ATR
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift()).abs()
    low_close = (df["Low"] - df["Close"].shift()).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR_14"] = true_range.rolling(14).mean()

    # MACD
    ema12 = df["Close"].ewm(span=12).mean()
    ema26 = df["Close"].ewm(span=26).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    # Candle features
    df["Body"] = df["Close"] - df["Open"]
    df["Range"] = df["High"] - df["Low"]
    df["UpperWick"] = df["High"] - df[["Close", "Open"]].max(axis=1)
    df["LowerWick"] = df[["Close", "Open"]].min(axis=1) - df["Low"]

    # Slopes normalized by ATR
    df["EMA9_Slope"] = df["EMA_9"].diff() / (df["ATR_14"] + 1e-8)
    df["EMA21_Slope"] = df["EMA_21"].diff() / (df["ATR_14"] + 1e-8)
    df["MACD_Slope"] = df["MACD_Hist"].diff() / (df["ATR_14"] + 1e-8)

    # OPTIONAL TA indicators
    try:
        import ta
        adx = ta.trend.ADXIndicator(
            high=df["High"], low=df["Low"], close=df["Close"], window=14
        )
        df["ADX_14"] = adx.adx()

        bb = ta.volatility.BollingerBands(
            close=df["Close"], window=20, window_dev=2
        )
        df["BB_Width"] = (
            bb.bollinger_hband() - bb.bollinger_lband()
        ) / (df["Close"] + 1e-8)

        obv = ta.volume.OnBalanceVolumeIndicator(
            close=df["Close"], volume=df["Volume"]
        )
        df["OBV"] = obv.on_balance_volume()

    except Exception:
        df["ADX_14"] = df["BB_Width"] = df["OBV"] = np.nan

    # Candle patterns
    df["BullishEngulfing"] = (
        (df["Body"] > 0)
        & (df["Body"].shift(1) < 0)
        & (df["Open"] < df["Close"].shift(1))
        & (df["Close"] > df["Open"].shift(1))
    ).astype(int)

    df["BearishEngulfing"] = (
        (df["Body"] < 0)
        & (df["Body"].shift(1) > 0)
        & (df["Open"] > df["Close"].shift(1))
        & (df["Close"] < df["Open"].shift(1))
    ).astype(int)

    return df


# ===============================
# FEATURES USED FOR ML
# ===============================
FEATURES = [
    "Close", "High", "Low", "Open", "Volume",
    "EMA_9", "EMA_21", "RSI_14", "ATR_14",
    "MACD", "MACD_Signal", "MACD_Hist",
    "Body", "Range", "UpperWick", "LowerWick",
    "EMA9_Slope", "EMA21_Slope", "MACD_Slope",
    "BullishEngulfing", "BearishEngulfing",
    "ADX_14", "BB_Width", "OBV"
]

# ===============================
# LIVE STATE & RISK MANAGEMENT
# ===============================

last_state = "FLAT"
entry_price = None
sl = None
tp = None

capital = 100000
risk_per_trade = 0.01
max_daily_loss = 0.05
daily_pnl = 0.0

# ===============================
# Logging system (fixed)
# ===============================
log_path = "nifty_trades_log.csv"

def log_trade(record: dict):
    df_log = pd.DataFrame([record])
    header = not os.path.exists(log_path)     # Proper file existence check
    df_log.to_csv(log_path, mode="a", index=False, header=header)


# ===============================
# CONFIDENCE HISTORY FOR THRESHOLD ADAPTATION
# ===============================
conf_hist = []


# ===============================
# NEW ADAPTIVE THRESHOLDS (Copilot Version)
# ===============================
def adaptive_thresholds(adx_value, conf_hist):

    # ---- Base thresholds ----
    base_up = 0.55
    base_down = 0.55
    base_rev = 0.60

    # ---- Trend-based adjustment using ADX ----
    if pd.notna(adx_value) and adx_value > 25:      # Strong trend
        base_up -= 0.05
        base_down -= 0.05

    elif pd.notna(adx_value) and adx_value < 15:    # Sideways market
        base_up += 0.05
        base_down += 0.05

    # ---- Confidence stabilization ----
    if len(conf_hist) >= 10:
        avg_conf = np.mean(conf_hist[-10:])

        if avg_conf < 0.60:
            base_up += 0.05
            base_down += 0.05

        elif avg_conf > 0.70:
            base_up -= 0.05
            base_down -= 0.05

    # ---- Copilot’s loosened minimums ----
    up = max(0.48, min(0.55, base_up))      # Before: 0.55 min
    down = max(0.48, min(0.55, base_down))  # Before: 0.55 min
    rev = max(0.50, min(0.70, base_rev))    # Before: 0.55 min

    return up, down, rev


# ===============================
# NEW CONFIDENCE-WEIGHTED POSITION SIZE
# ===============================
def position_size(atr, price, prob):
    """
    ATR defines risk distance.
    Confidence controls quantity.
    """
    risk_amt = capital * risk_per_trade
    stop_distance = atr * 1.5

    base_qty = max(1, int(risk_amt / max(1.0, stop_distance)))

    # Copilot addition → more confidence = slightly bigger size
    qty = int(base_qty * (0.5 + prob))

    return max(1, qty)

# ===============================
# CORE LIVE TRADING LOOP
# ===============================


def fetch_and_predict():
    global last_state, entry_price, sl, tp, capital, daily_pnl, conf_hist

    # -------- Fetch Data --------
    df = yf.download("^NSEI", interval="5m", period="2d",
                     auto_adjust=False, progress=False, threads=False)

    if df is None or df.empty:
        print("⚠️ Data fetch failed or empty.")
        return

    # Fix multi-index
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    df = df.reset_index()
    df = compute_indicators(df)
    df = df.dropna(subset=FEATURES)

    latest = df.iloc[-1]
    X_live = latest[FEATURES].values.reshape(1, -1)

    # -------- Model Prediction --------
    proba = model.predict_proba(X_live)[0]
    price = float(latest["Close"])
    body = float(latest["Body"])
    atr = float(latest["ATR_14"])
    adx_val = float(latest["ADX_14"]) if pd.notna(latest["ADX_14"]) else np.nan

    main_conf = max(proba[0], proba[2])
    conf_hist.append(main_conf)

    up_thresh, down_thresh, reversal_thresh = adaptive_thresholds(adx_val, conf_hist)
    qty = position_size(atr, price, main_conf)

    # -------- Print Status --------
    print("\n----------------------------------")
    print(f"🕒 {datetime.now().strftime('%H:%M:%S')}")
    print(f"NIFTY Price: {price:.2f}")
    print(f"ML → DOWN={proba[0]:.2f}, FLAT={proba[1]:.2f}, UP={proba[2]:.2f}")
    print(f"Body={body:.2f} | ATR={atr:.2f} | ADX={adx_val}")
    print(f"Thresholds → UP={up_thresh:.2f}, DOWN={down_thresh:.2f}, REV={reversal_thresh:.2f}")

    # -------- Trading Hours Restriction --------
    hour = datetime.now().hour
    if hour < 9 or hour >= 16:
        print("🕘 Outside trading hours → HOLD")
        print("----------------------------------\n")
        return

    # ==========================================
    #              ENTRY LOGIC
    # ==========================================
    if last_state == "FLAT":

        # BUY Logic (Hybrid)
        if (proba[2] > up_thresh and body > 0.05 * atr) or \
           (proba[2] > 0.50 and body > 1.5 * atr):

            last_state = "BUY"
            entry_price = price
            sl = round(price - atr * 1.5, 2)
            tp = round(price + atr * 2.0, 2)

            print(f"🟢 BUY | Qty={qty} | Entry={entry_price} | SL={sl} | TP={tp}")
            log_trade({
                "ts": datetime.now(), "action": "BUY", "qty": qty,
                "entry": entry_price, "sl": sl, "tp": tp,
                "proba_up": proba[2], "proba_down": proba[0],
                "capital": capital, "daily_pnl": daily_pnl
            })

        # SELL Logic (Hybrid)
        elif (proba[0] > down_thresh and body < -0.05 * atr) or \
             (proba[0] > 0.50 and body < -1.5 * atr):

            last_state = "SELL"
            entry_price = price
            sl = round(price + atr * 1.5, 2)
            tp = round(price - atr * 2.0, 2)

            print(f"🔴 SELL | Qty={qty} | Entry={entry_price} | SL={sl} | TP={tp}")
            log_trade({
                "ts": datetime.now(), "action": "SELL", "qty": qty,
                "entry": entry_price, "sl": sl, "tp": tp,
                "proba_up": proba[2], "proba_down": proba[0],
                "capital": capital, "daily_pnl": daily_pnl
            })

        else:
            print("⚪ HOLD")

    # ==========================================
    #              EXIT LOGIC — BUY
    # ==========================================
    elif last_state == "BUY":

        if price <= sl:
            pnl = (price - entry_price) * qty
            capital += pnl; daily_pnl += pnl
            print(f"❌ EXIT BUY — SL HIT | PnL={pnl:.2f}")
            log_trade({"ts": datetime.now(), "action": "EXIT_BUY_SL",
                       "exit": price, "pnl": pnl,
                       "capital": capital, "daily_pnl": daily_pnl})
            last_state = "FLAT"

        elif price >= tp:
            pnl = (price - entry_price) * qty
            capital += pnl; daily_pnl += pnl
            print(f"🎯 EXIT BUY — TARGET HIT | PnL={pnl:.2f}")
            log_trade({"ts": datetime.now(), "action": "EXIT_BUY_TP",
                       "exit": price, "pnl": pnl,
                       "capital": capital, "daily_pnl": daily_pnl})
            last_state = "FLAT"

       

        else:
            print(f"🟢 HOLD BUY | SL={sl} | TP={tp}")

    # ==========================================
    #              EXIT LOGIC — SELL
    # ==========================================
    elif last_state == "SELL":

        if price >= sl:
            pnl = (entry_price - price) * qty
            capital += pnl; daily_pnl += pnl
            print(f"❌ EXIT SELL — SL HIT | PnL={pnl:.2f}")
            log_trade({"ts": datetime.now(), "action": "EXIT_SELL_SL",
                       "exit": price, "pnl": pnl,
                       "capital": capital, "daily_pnl": daily_pnl})
            last_state = "FLAT"

        elif price <= tp:
            pnl = (entry_price - price) * qty
            capital += pnl; daily_pnl += pnl
            print(f"🎯 EXIT SELL — TARGET HIT | PnL={pnl:.2f}")
            log_trade({"ts": datetime.now(), "action": "EXIT_SELL_TP",
                       "exit": price, "pnl": pnl,
                       "capital": capital, "daily_pnl": daily_pnl})
            last_state = "FLAT"

     

        else:
            print(f"🔴 HOLD SELL | SL={sl} | TP={tp}")

    # ==========================================
    #           DAILY LOSS PROTECTION
    # ==========================================
    if daily_pnl < -capital * max_daily_loss:
        print(f"⛔ Max daily loss reached. Cooling down 30 min…")
        time.sleep(1800)

    print("----------------------------------\n")


# ===============================
# MAIN LOOP
# ===============================
print("🚀 NIFTY 50 SCALPING MODE STARTED (5m)")
while True:
    try:
        fetch_and_predict()
        time.sleep(300)     # 5 minutes
    except KeyboardInterrupt:
        print("⛔ Bot stopped.")
        break
