# build_dataset_nifty_improved.py
import yfinance as yf
import pandas as pd
import numpy as np
import ta

# ===============================
# SETTINGS
# ===============================
symbol = "^NSEI"
interval = "5m"
period = "60d"
auto_adjust = False  # set explicitly to avoid confusion

print(f"📥 Downloading {symbol} ({interval}, {period}) ...")
data = yf.download(symbol, interval=interval, period=period, auto_adjust=auto_adjust, progress=False, threads=False)

if data is None or data.empty:
    print("❌ No data. Try again.")
    raise SystemExit()

print(f"✅ Downloaded {len(data)} rows.")

# ===============================
# CLEAN OHLCV STRUCTURE
# ===============================
df = data.copy().reset_index()

if isinstance(df.columns, pd.MultiIndex):
    df.columns = [c[0] for c in df.columns]

# Ensure float types
for col in ["Open", "High", "Low", "Close", "Volume"]:
    df[col] = df[col].astype(float)

# ===============================
# TECHNICAL INDICATORS (PAST-ONLY)
# ===============================
print("➕ Adding technical indicators...")

# EMAs
df["EMA_9"] = df["Close"].ewm(span=9, adjust=False).mean()
df["EMA_21"] = df["Close"].ewm(span=21, adjust=False).mean()

# RSI
df["RSI_14"] = ta.momentum.RSIIndicator(close=df["Close"], window=14).rsi()

# ATR
atr = ta.volatility.AverageTrueRange(high=df["High"], low=df["Low"], close=df["Close"], window=14)
df["ATR_14"] = atr.average_true_range()

# MACD
macd = ta.trend.MACD(df["Close"])
df["MACD"] = macd.macd()
df["MACD_Signal"] = macd.macd_signal()
df["MACD_Hist"] = macd.macd_diff()

# Candle features
df["Body"] = df["Close"] - df["Open"]
df["Range"] = df["High"] - df["Low"]
df["UpperWick"] = df["High"] - df[["Close", "Open"]].max(axis=1)
df["LowerWick"] = df[["Close", "Open"]].min(axis=1) - df["Low"]

# Slopes (normalize by ATR to reduce scale sensitivity)
df["EMA9_Slope"] = df["EMA_9"].diff() / (df["ATR_14"] + 1e-8)
df["EMA21_Slope"] = df["EMA_21"].diff() / (df["ATR_14"] + 1e-8)
df["MACD_Slope"] = df["MACD_Hist"].diff() / (df["ATR_14"] + 1e-8)

# Additional features: ADX, Bollinger Band width, OBV
adx = ta.trend.ADXIndicator(high=df["High"], low=df["Low"], close=df["Close"], window=14)
df["ADX_14"] = adx.adx()
bb = ta.volatility.BollingerBands(close=df["Close"], window=20, window_dev=2)
df["BB_Width"] = (bb.bollinger_hband() - bb.bollinger_lband()) / (df["Close"] + 1e-8)
obv = ta.volume.OnBalanceVolumeIndicator(close=df["Close"], volume=df["Volume"])
df["OBV"] = obv.on_balance_volume()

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

# ===============================
# LABELING (FUTURE DIRECTION)
# ===============================
# 12 candles ≈ 1 hour horizon
future_close = df["Close"].shift(-12)
df["Return_fwd"] = (future_close - df["Close"]) / df["Close"]

# Volatility-adjusted thresholds: k * ATR/Close
k = 0.6  # scale factor; tune via CV
vol_thresh = (df["ATR_14"] / (df["Close"] + 1e-8)) * k

# Label: 1=UP, 0=DOWN, -1=FLAT
df["Label"] = np.where(
    df["Return_fwd"] > vol_thresh, 1,
    np.where(df["Return_fwd"] < -vol_thresh, 0, -1)
)

# Remove rows where future is unknown
df = df.dropna(subset=["Return_fwd", "EMA_9", "EMA_21", "RSI_14", "ATR_14", "MACD", "MACD_Signal", "MACD_Hist"])

print(f"✅ Final dataset shape: {df.shape}")

# ===============================
# SAVE DATASET
# ===============================
out_path = "nifty50_hybrid_features_5m_improved.csv"
df.to_csv(out_path, index=False)
print(f"📁 Saved to: {out_path}")