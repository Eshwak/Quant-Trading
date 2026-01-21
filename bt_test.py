# =====================================================
# IMPORTS
# =====================================================
import backtrader as bt
import pandas as pd
import numpy as np
import pickle

# =====================================================
# LOAD MODEL
# =====================================================
MODEL_PATH = "nifty50_xgb_hybrid_3class.pkl"
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

print("✅ XGBoost model loaded")

# =====================================================
# LOAD DATA
# =====================================================
CSV_PATH = "nifty50_hybrid_features_5m.csv"
df = pd.read_csv(CSV_PATH)

df["Datetime"] = pd.to_datetime(df["Datetime"]).dt.tz_localize(None)
df.set_index("Datetime", inplace=True)

CORE_COLS = ["Open", "High", "Low", "Close", "Volume"]
FEATURE_COLUMNS = [c for c in df.columns if c not in CORE_COLS + ["Label"]]

print(f"🧠 Total ML features: {len(FEATURE_COLUMNS)}")

# =====================================================
# CUSTOM DATA FEED
# =====================================================
class MLData(bt.feeds.PandasData):
    lines = tuple(FEATURE_COLUMNS)

    params = (
        ('datetime', None),
        ('open', 'Open'),
        ('high', 'High'),
        ('low', 'Low'),
        ('close', 'Close'),
        ('volume', 'Volume'),
    ) + tuple((c, c) for c in FEATURE_COLUMNS)

# =====================================================
# STRATEGY
# =====================================================
class XGBStrategy(bt.Strategy):

    params = dict(
        stake=1,
        up_thresh=0.55,
        down_thresh=0.55,
        sl_atr=1.2,
        tp_atr=2.0,
        atr_period=14
    )

    def __init__(self):
        self.order = None
        self.atr = bt.ind.ATR(self.data, period=self.p.atr_period)

    def next(self):
        if self.order:
            return

        # ✅ CORRECT FEATURE ACCESS
        features = [getattr(self.data, c)[0] for c in FEATURE_COLUMNS]
        X = np.array(features, dtype=float).reshape(1, -1)

        down_p, flat_p, up_p = model.predict_proba(X)[0]
        price = self.data.close[0]

        # ---------------- ENTRY ----------------
        if not self.position:
            if up_p > self.p.up_thresh:
                self.order = self.buy(size=self.p.stake)
                self.sl = price - self.p.sl_atr * self.atr[0]
                self.tp = price + self.p.tp_atr * self.atr[0]
                print(f"🟢 BUY @ {price:.2f}")

            elif down_p > self.p.down_thresh:
                self.order = self.sell(size=self.p.stake)
                self.sl = price + self.p.sl_atr * self.atr[0]
                self.tp = price - self.p.tp_atr * self.atr[0]
                print(f"🔴 SELL @ {price:.2f}")

        # ---------------- EXIT ----------------
        else:
            if self.position.size > 0 and (price <= self.sl or price >= self.tp):
                self.order = self.close()
                print(f"❌ EXIT BUY @ {price:.2f}")

            elif self.position.size < 0 and (price >= self.sl or price <= self.tp):
                self.order = self.close()
                print(f"❌ EXIT SELL @ {price:.2f}")

    def notify_order(self, order):
        if order.status in [order.Completed, order.Canceled, order.Rejected]:
            self.order = None

# =====================================================
# BACKTRADER ENGINE
# =====================================================
data = MLData(dataname=df)

cerebro = bt.Cerebro()
cerebro.addstrategy(XGBStrategy)
cerebro.adddata(data)

cerebro.broker.setcash(100000)
cerebro.broker.setcommission(commission=0.0003)

print(f"💰 Starting Portfolio: {cerebro.broker.getvalue():.2f}")

# =====================================================
# RUN
# =====================================================
cerebro.run()

print(f"💰 Final Portfolio: {cerebro.broker.getvalue():.2f}")
