import yfinance as yf
import pandas as pd
import ta
import numpy as np

# ===============================
# SETTINGS
# ===============================
symbol = "^NSEI"          # NIFTY 50
interval = "5m"
period = "60d"

print(f"📥 Downloading {symbol} ({interval}, {period}) ...")
data = yf.download(symbol, interval=interval, period=period, progress=False)

if data.empty:
    print("❌ No data. Try again.")
    exit()

print(f"✅ Downloaded {len(data)} rows.")

# ===============================
# CLEAN OHLCV STRUCTURE
# ===============================
df = data.copy().reset_index()

# Fix multi-index columns if present
if isinstance(df.columns, pd.MultiIndex):
    df.columns = [c[0] for c in df.columns]

# Flatten any 2D values
def flatten(col):
    return col.apply(
        lambda x: float(x[0]) if isinstance(x, (list, np.ndarray)) else float(x)
    )

for col in ["Open", "High", "Low", "Close", "Volume"]:
    df[col] = flatten(df[col])

# ===============================
# TECHNICAL INDICATORS
# ===============================
print("➕ Adding technical indicators...")

df["EMA_9"] = df["Close"].ewm(span=9, adjust=False).mean()
df["EMA_21"] = df["Close"].ewm(span=21, adjust=False).mean()

df["RSI_14"] = ta.momentum.RSIIndicator(
    close=df["Close"], window=14
).rsi()

atr = ta.volatility.AverageTrueRange(
    high=df["High"],
    low=df["Low"],
    close=df["Close"],
    window=14
)
df["ATR_14"] = atr.average_true_range()

macd = ta.trend.MACD(df["Close"])
df["MACD"] = macd.macd()
df["MACD_Signal"] = macd.macd_signal()
df["MACD_Hist"] = macd.macd_diff()

# ===============================
# CANDLE FEATURES
# ===============================
df["Body"] = df["Close"] - df["Open"]
df["Range"] = df["High"] - df["Low"]
df["UpperWick"] = df["High"] - df[["Close", "Open"]].max(axis=1)
df["LowerWick"] = df[["Close", "Open"]].min(axis=1) - df["Low"]

df["EMA9_Slope"] = df["EMA_9"].diff()
df["EMA21_Slope"] = df["EMA_21"].diff()
df["MACD_Slope"] = df["MACD_Hist"].diff()

# ===============================
# CANDLE PATTERNS
# ===============================
df["BullishEngulfing"] = np.where(
    (df["Body"] > 0) &
    (df["Body"].shift(1) < 0) &
    (df["Open"] < df["Close"].shift(1)) &
    (df["Close"] > df["Open"].shift(1)),
    1, 0
)

df["BearishEngulfing"] = np.where(
    (df["Body"] < 0) &
    (df["Body"].shift(1) > 0) &
    (df["Open"] > df["Close"].shift(1)) &
    (df["Close"] < df["Open"].shift(1)),
    1, 0
)

# ===============================
# LABELING (FUTURE DIRECTION)
# ===============================
# 12 candles = ~1 hour
future_close = df["Close"].shift(-12)
df["Return"] = (future_close - df["Close"]) / df["Close"]

# NIFTY moves slower than NVDA
df["Label"] = np.where(
    df["Return"] > 0.0015, 1,        # +0.15% UP
    np.where(df["Return"] < -0.0015, 0, -1)   # -0.15% DOWN
)

df.dropna(inplace=True)

print(f"✅ Final dataset shape: {df.shape}")

# ===============================
# SAVE DATASET
# ===============================
df.to_csv("nifty50_hybrid_features_5m.csv", index=False)
print("📁 Saved to: nifty50_hybrid_features_5m.csv")
