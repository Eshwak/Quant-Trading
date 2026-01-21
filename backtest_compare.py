import yfinance as yf
import pandas as pd
import ta

# ---------- FETCH DATA ----------
print("📥 Fetching data...")
data = yf.download("RELIANCE.NS", interval="5m", period="15d")

if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

# ---------- COMMON INDICATORS ----------
data["EMA9"] = data["Close"].ewm(span=9, adjust=False).mean()
data["EMA21"] = data["Close"].ewm(span=21, adjust=False).mean()
data["RSI"] = ta.momentum.RSIIndicator(data["Close"], window=14).rsi()
data["ATR"] = ta.volatility.AverageTrueRange(data["High"], data["Low"], data["Close"], window=14).average_true_range()
data["AvgVol"] = data["Volume"].rolling(window=10).mean()
if data["Volume"].sum() > 0:
    data["VWAP"] = (data["Volume"] * (data["High"] + data["Low"] + data["Close"]) / 3).cumsum() / data["Volume"].cumsum()
else:
    data["VWAP"] = data["Close"]

# ---------- STRATEGY 1: Simple Bot ----------
def simple_signal(row):
    if (row["EMA9"] > row["EMA21"]) and (row["RSI"] < 60) and (row["Close"] > row["VWAP"]):
        return 1  # BUY
    elif (row["EMA9"] < row["EMA21"]) and (row["RSI"] > 40) and (row["Close"] < row["VWAP"]):
        return -1  # SELL
    else:
        return 0  # HOLD

data["simple_signal"] = data.apply(simple_signal, axis=1)

# ---------- STRATEGY 2: Risk-Filtered Bot ----------
def risk_filtered_signal(row):
    volatility_ok = row["ATR"] > 0.1 * row["Close"] / 100
    volume_ok = row["Volume"] > 0.7 * row["AvgVol"]
    trend_strength_ok = abs(row["EMA9"] - row["EMA21"]) > 0.05 * row["Close"] / 100

    if not (volatility_ok and volume_ok and trend_strength_ok):
        return 0  # HOLD if risk filter blocks trade

    if (row["EMA9"] > row["EMA21"]) and (row["RSI"] < 60) and (row["Close"] > row["VWAP"]):
        return 1  # BUY
    elif (row["EMA9"] < row["EMA21"]) and (row["RSI"] > 40) and (row["Close"] < row["VWAP"]):
        return -1  # SELL
    else:
        return 0

data["filtered_signal"] = data.apply(risk_filtered_signal, axis=1)

# ---------- BACKTEST FUNCTION ----------
def backtest(df, signal_col):
    df = df.copy()
    df["Position"] = df[signal_col].replace(0, method="ffill")  # hold last position
    df["Returns"] = df["Close"].pct_change()
    df["Strategy_Returns"] = df["Position"].shift(1) * df["Returns"]

    # Convert positions to trade entries/exits
    df["TradeChange"] = df["Position"].diff().fillna(0)
    trades = df[df["TradeChange"] != 0]

    # Calculate trade outcomes
    wins, losses = 0, 0
    for i in range(1, len(trades)):
        entry_price = df.iloc[df.index.get_loc(trades.index[i-1])]["Close"]
        exit_price = df.iloc[df.index.get_loc(trades.index[i])]["Close"]
        position = trades["Position"].iloc[i-1]
        profit = (exit_price - entry_price) * position
        if profit > 0:
            wins += 1
        elif profit < 0:
            losses += 1

    total_trades = wins + losses
    success_rate = (wins / total_trades * 100) if total_trades > 0 else 0
    return {
        "Trades": total_trades,
        "Wins": wins,
        "Losses": losses,
        "Success%": round(success_rate, 2),
        "TotalReturn%": round(df["Strategy_Returns"].cumsum().iloc[-1] * 100, 2)
    }

# ---------- RUN BACKTEST ----------
print("⚙️ Backtesting both bots...\n")

simple_results = backtest(data, "simple_signal")
filtered_results = backtest(data, "filtered_signal")

# ---------- COMPARE RESULTS ----------
comparison = pd.DataFrame([simple_results, filtered_results],
                          index=["Simple Bot", "Risk-Filtered Bot"])

print(comparison)
