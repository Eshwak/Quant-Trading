# train_xgb_nifty_improved.py
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import TimeSeriesSplit
import pickle

print("📂 Loading nifty50_hybrid_features_5m_improved.csv ...")
df = pd.read_csv("nifty50_hybrid_features_5m_improved.csv")

# Remove Datetime if present
if "Datetime" in df.columns:
    df = df.drop(columns=["Datetime"])

# Map labels -1,0,1 → 0,1,2
label_map = {-1: 0, 0: 1, 1: 2}
df["Label"] = df["Label"].map(label_map)
df = df[df["Label"].isin([0, 1, 2])].copy()

# Feature list (match live bot!)
FEATURES = [
    "Close","High","Low","Open","Volume",
    "EMA_9","EMA_21","RSI_14","ATR_14",
    "MACD","MACD_Signal","MACD_Hist",
    "Body","Range","UpperWick","LowerWick",
    "EMA9_Slope","EMA21_Slope","MACD_Slope",
    "BullishEngulfing","BearishEngulfing",
    "ADX_14","BB_Width","OBV"
]

# Ensure all exist
missing = [f for f in FEATURES if f not in df.columns]
if missing:
    raise ValueError(f"Missing features: {missing}")

X = df[FEATURES].astype(float).values
y = df["Label"].values

print("🧪 Time-series cross-validation (5 folds) ...")
tscv = TimeSeriesSplit(n_splits=5)

# Class weights to reduce imbalance
# Compute inverse-frequency weights
counts = pd.Series(y).value_counts().to_dict()
total = len(y)
class_weight = {cls: total / (len(counts) * counts.get(cls, 1)) for cls in counts}

model = XGBClassifier(
    n_estimators=600,
    learning_rate=0.03,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    tree_method="hist",
    reg_lambda=2.0,
    reg_alpha=0.5,
    scale_pos_weight=1.0  # for multi-class we’ll handle via sample weights
)

cv_accs = []
fold = 0
for train_idx, val_idx in tscv.split(X):
    fold += 1
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    # Sample weights based on class weights
    w_train = np.array([class_weight[int(cls)] for cls in y_train])

    model.fit(X_train, y_train, sample_weight=w_train)
    y_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    cv_accs.append(acc)
    print(f"📊 Fold {fold} accuracy: {acc:.4f}")

print(f"✅ CV mean accuracy: {np.mean(cv_accs):.4f} ± {np.std(cv_accs):.4f}")

# Final train/test split (last 20% as test, no shuffle)
cut = int(len(X) * 0.8)
X_train, X_test = X[:cut], X[cut:]
y_train, y_test = y[:cut], y[cut:]
w_train = np.array([class_weight[int(cls)] for cls in y_train])

print("🧠 Training final model on train split ...")
model.fit(X_train, y_train, sample_weight=w_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"🎯 Test accuracy: {acc:.4f}")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, digits=4))

# Feature importance
importances = model.feature_importances_
fi = pd.DataFrame({"feature": FEATURES, "importance": importances}).sort_values("importance", ascending=False)
print("\n🔎 Top 10 features by importance:")
print(fi.head(10).to_string(index=False))

# Save model
out_model = "nifty50_xgb_hybrid_3class_improved.pkl"
pickle.dump(model, open(out_model, "wb"))
print(f"💾 Saved model to {out_model}")