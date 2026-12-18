# ==========================================
# TRAIN MODEL - INDIAN GOLD PRICE PREDICTION
# ==========================================

# -----------------------------
# 1. IMPORT LIBRARIES
# -----------------------------
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# -----------------------------
# 2. LOAD DATASET
# -----------------------------
df = pd.read_csv("GoldPrice.csv")

# -----------------------------
# 3. REMOVE MISSING VALUES
# -----------------------------
df.dropna(inplace=True)

# -----------------------------
# 4. CONVERT DATE COLUMN
# -----------------------------
df['Date'] = pd.to_datetime(df['Date'])

# -----------------------------
# 5. SORT DATA BY DATE
# -----------------------------
df = df.sort_values('Date')

# -----------------------------
# 6. CREATE TARGET COLUMN
# Tomorrow Price
# -----------------------------
df['Tomorrow_Price'] = df['Price'].shift(-1)

# Remove last null row
df.dropna(inplace=True)

# -----------------------------
# 7. FEATURES & TARGET
# -----------------------------
X = df[['Price']]

y = df['Tomorrow_Price']

# -----------------------------
# 8. TRAIN TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# 9. TRAIN LINEAR REGRESSION
# -----------------------------
model = LinearRegression()

model.fit(X_train, y_train)

# -----------------------------
# 10. MODEL EVALUATION
# -----------------------------
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

r2 = r2_score(y_test, predictions)

print("\nModel Performance")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

# -----------------------------
# 11. SAVE TRAINED MODEL
# -----------------------------
joblib.dump(model, "gold_price_model.pkl")

print("\nModel Saved Successfully!")