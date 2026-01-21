import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings("ignore")

print("📂 Loading nifty50_hybrid_features_5m.csv ...")
df = pd.read_csv("nifty50_hybrid_features_5m.csv")

# ----------------------------------------------------
# Remove Datetime column (XGBoost cannot use it)
# ----------------------------------------------------
if "Datetime" in df.columns:
    df = df.drop(columns=["Datetime"])

# ----------------------------------------------------
# Map labels -1,0,1 → 0,1,2
# ----------------------------------------------------
mapping = {-1: 0, 0: 1, 1: 2}
df["Label"] = df["Label"].map(mapping)

# Keep only valid values
df = df[df["Label"].isin([0, 1, 2])]

# ----------------------------------------------------
# Split features & labels
# ----------------------------------------------------
X = df.drop(columns=["Label"])
y = df["Label"]

# Convert all features explicitly to float
X = X.astype(float)

print("🧠 Training 3-Class XGBoost model for NIFTY 50 ...")

model = XGBClassifier(
    n_estimators=400,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    tree_method="hist"
)

# ----------------------------------------------------
# Train-test split (time-based)
# ----------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# ----------------------------------------------------
# Train model
# ----------------------------------------------------
model.fit(X_train, y_train)

# ----------------------------------------------------
# Evaluation
# ----------------------------------------------------
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"📊 Accuracy: {acc:.4f}")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ----------------------------------------------------
# Save trained model
# ----------------------------------------------------
import pickle
pickle.dump(model, open("nifty50_xgb_hybrid_3class.pkl", "wb"))
print("✅ Saved model to nifty50_xgb_hybrid_3class.pkl")
