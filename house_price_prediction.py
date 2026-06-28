"""
House Price Prediction using Regression
-----------------------------------------
Predicts house prices based on features like area, bedrooms, bathrooms,
age of property, and location score, using Linear Regression and
Random Forest Regressor. Includes EDA, preprocessing, training,
evaluation, and visualization.

Author: Harish Ojha
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "house_data.csv")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------------------------------------------------
# 1. Generate a realistic synthetic housing dataset (1000 rows)
# -----------------------------------------------------------------
def generate_dataset(n=1000, seed=42):
    rng = np.random.default_rng(seed)

    area_sqft = rng.normal(1500, 600, n).clip(400, 5000)
    bedrooms = rng.integers(1, 6, n)
    bathrooms = rng.integers(1, 4, n)
    age_years = rng.integers(0, 40, n)
    location_score = rng.uniform(1, 10, n)  # 1 = far/low-demand, 10 = prime location

    # Realistic price formula + noise
    price = (
        area_sqft * 120
        + bedrooms * 50000
        + bathrooms * 30000
        - age_years * 1500
        + location_score * 40000
        + rng.normal(0, 50000, n)
    )
    price = price.clip(min=300000)

    df = pd.DataFrame({
        "area_sqft": area_sqft.round(0),
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "age_years": age_years,
        "location_score": location_score.round(2),
        "price": price.round(0),
    })
    return df


df = generate_dataset()
df.to_csv(DATA_PATH, index=False)
print(f"Dataset saved -> {DATA_PATH}")
print(df.head())
print("\nDataset summary:")
print(df.describe())

# -----------------------------------------------------------------
# 2. EDA - correlation heatmap
# -----------------------------------------------------------------
plt.figure(figsize=(7, 5))
sns.heatmap(df.corr(), annot=True, cmap="Blues", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "correlation_heatmap.png"), dpi=120)
plt.close()

# -----------------------------------------------------------------
# 3. Train/test split + scaling
# -----------------------------------------------------------------
X = df.drop(columns=["price"])
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------------------------------------------
# 4. Train models
# -----------------------------------------------------------------
results = {}

lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
pred_lr = lr.predict(X_test_scaled)
results["Linear Regression"] = pred_lr

rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)
results["Random Forest"] = pred_rf

# -----------------------------------------------------------------
# 5. Evaluate
# -----------------------------------------------------------------
print("\nModel Evaluation:")
metrics_table = []
for name, pred in results.items():
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)
    metrics_table.append([name, mae, rmse, r2])
    print(f"{name:18s}  MAE: {mae:,.0f}   RMSE: {rmse:,.0f}   R2: {r2:.3f}")

metrics_df = pd.DataFrame(metrics_table, columns=["Model", "MAE", "RMSE", "R2"])
metrics_df.to_csv(os.path.join(OUT_DIR, "model_metrics.csv"), index=False)

# -----------------------------------------------------------------
# 6. Visualization - Actual vs Predicted (best model: Random Forest)
# -----------------------------------------------------------------
plt.figure(figsize=(6, 6))
plt.scatter(y_test, pred_rf, alpha=0.5, color="#1F4E79")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Random Forest: Actual vs Predicted House Price")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "actual_vs_predicted.png"), dpi=120)
plt.close()

# Feature importance
plt.figure(figsize=(6, 4))
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
importances.plot(kind="barh", color="#1F4E79")
plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "feature_importance.png"), dpi=120)
plt.close()

print(f"\nPlots and metrics saved in: {OUT_DIR}")
