import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# ==========================================
# 1. GENERATE / LOAD REAL-WORLD RETAIL DATA
# ==========================================
# Simulating 500 rows of retail sales data across different stores
np.random.seed(42)
n_samples = 500

data = {
    "Store_ID": np.random.randint(101, 106, n_samples),
    "Store_Size_sqft": np.random.choice(
        [5000, 10000, 15000, 25000], n_samples, p=[0.2, 0.4, 0.3, 0.1]
    ),
    "Daily_Customers": np.random.randint(300, 1500, n_samples),
    "Promotion_Active": np.random.choice([0, 1], n_samples, p=[0.4, 0.6]),
    "Holiday_Season": np.random.choice([0, 1], n_samples, p=[0.85, 0.15]),
}

df = pd.DataFrame(data)

# Creating a realistic target variable (Daily_Sales_USD) with some noise
df["Daily_Sales_USD"] = (
    (df["Daily_Customers"] * 15)
    + (df["Store_Size_sqft"] * 0.2)
    + (df["Promotion_Active"] * 2500)
    + (df["Holiday_Season"] * 5000)
    + np.random.normal(0, 1200, n_samples)
)

print("--- Dataset Sample ---")
print(df.head())

# ==========================================
# 2. END-TO-END DATA ANALYSIS & INSIGHTS
# ==========================================
print("\n--- Summary Statistics ---")
print(df.describe().T)

# Visualizing Key Correlations
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap="mako", fmt=".2f", linewidths=0.5)
plt.title("Retail Feature Correlation Matrix")
plt.tight_layout()
plt.show()

# Visualizing Impact of Promotions on Sales
plt.figure(figsize=(7, 5))
sns.boxplot(
    data=df,
    x="Promotion_Active",
    y="Daily_Sales_USD",
    hue="Promotion_Active",
    palette="Set2",
    legend=False,
)
plt.title("Impact of Active Promotions on Daily Sales")
plt.xticks([0, 1], ["No Promo", "Promo Active"])
plt.tight_layout()
plt.show()

# ==========================================
# 3. PREDICTIVE MODELING (MACHINE LEARNING)
# ==========================================
# Splitting Features and Target
X = df.drop(columns=["Daily_Sales_USD", "Store_ID"])
y = df["Daily_Sales_USD"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Training a Random Forest Regressor
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions & Evaluation
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n--- Model Performance Evaluation ---")
print(f"Mean Absolute Error (MAE): ${mae:.2f}")
print(f"R² Score (Variance Explained): {r2:.4f}")

# Feature Importance Breakdown
importances = model.feature_importances_
feature_names = X.columns
model_features = pd.DataFrame(
    {"Feature": feature_names, "Importance": importances}
).sort_values(by="Importance", ascending=False)

plt.figure(figsize=(8, 4))
sns.barplot(data=model_features, x="Importance", y="Feature", hue="Feature", palette="viridis", legend=False)
plt.title("Feature Importance in Predicting Daily Retail Sales")
plt.tight_layout()
plt.show()
