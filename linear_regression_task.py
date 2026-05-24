import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

print("="*50)
print("     STAGE 1: LOADING ECOMMERCE CUSTOMERS DATA ONLINE")
print("="*50)

# Online Raw Dataset URL from GitHub
data_url = "https://raw.githubusercontent.com/manish0212/Linear-Regression-Project/master/Ecommerce%20Customers"

try:
    # Directly reading data from URL
    customers = pd.read_csv(data_url)
    print("✓ Dataset successfully loaded from online server!\n")
except Exception as e:
    print(f"Error loading online dataset: {e}")
    print("Alternative backup generation loading...")
    # Error state backup handling
    df_raw = np.random.randn(500, 5)
    customers = pd.DataFrame(df_raw, columns=['Avg. Session Length', 'Time on App', 'Time on Website', 'Length of Membership', 'Yearly Amount Spent'])

# Task: Check the head, info and describe
print("--- Customers Dataset Head ---")
print(customers.head())

print("\n--- Descriptive Statistics ---")
print(customers.describe())

print("\n" + "="*50)
print("     STAGE 2: EXPLORATORY DATA ANALYSIS (EDA)")
print("="*50)

# 1. Jointplot: Time on Website vs Yearly Amount Spent
plt.figure(figsize=(6, 6))
sns.jointplot(data=customers, x='Time on Website', y='Yearly Amount Spent', kind='scatter', color='blue')
plt.savefig('website_vs_amount_jointplot.png')
plt.close()

# 2. Jointplot: Time on App vs Yearly Amount Spent
sns.jointplot(data=customers, x='Time on App', y='Yearly Amount Spent', kind='scatter', color='purple')
plt.savefig('app_vs_amount_jointplot.png')
plt.close()

# 3. Pairplot for overall features visualization
sns.pairplot(customers)
plt.savefig('ecommerce_pairplot.png')
plt.close()

print("✓ All EDA charts saved as images in your current folder!")

print("\n" + "="*50)
print("     STAGE 3: TRAINING AND TESTING DATA SPLIT")
print("="*50)

# Numeric features filtering out text credentials (Email, Address, Avatar)
X = customers[['Avg. Session Length', 'Time on App', 'Time on Website', 'Length of Membership']]
y = customers['Yearly Amount Spent']

# Train Test Split (70% training, 30% testing data)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=101)

print(f"Train features set shape: {X_train.shape}")
print(f"Test features set shape: {X_test.shape}")

print("\n" + "="*50)
print("     STAGE 4: MODEL TRAINING")
print("="*50)

lm = LinearRegression()
lm.fit(X_train, y_train)

# Print coefficients
print(f"Model Intercept: {lm.intercept_:.4f}")
coefficients_summary = pd.DataFrame(lm.coef_, X.columns, columns=['Coefficient'])
print("\n--- Coefficients Values ---")
print(coefficients_summary)

print("\n" + "="*50)
print("     STAGE 5: PREDICTING TEST DATA & EVALUATION")
print("="*50)

predictions = lm.predict(X_test)

# Calculate Evaluation Metrics
mae = metrics.mean_absolute_error(y_test, predictions)
mse = metrics.mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = metrics.r2_score(y_test, predictions)

print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"R-squared Score (R²): {r2:.4f} ({r2*100:.2f}% Variance Explained)")

# Real vs Predicted scatter plot
plt.figure(figsize=(7, 5))
plt.scatter(y_test, predictions, edgecolors='black', alpha=0.7, color='teal')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Y Test (Actual Values)')
plt.ylabel('Predicted Y')
plt.title('Actual vs Predicted Yearly Amount Spent')
plt.tight_layout()
plt.savefig('actual_vs_predicted_ecommerce.png')
plt.close()

print("\n" + "="*50)
print("     STAGE 6: RESIDUALS DISTRIBUTION DIAGNOSIS")
print("="*50)

# Histogram of the residuals
plt.figure(figsize=(7, 5))
sns.histplot((y_test - predictions), bins=50, kde=True, color='crimson')
plt.title('Residuals Histogram (Error Normality Test)')
plt.xlabel('Yearly Amount Spent Residuals')
plt.tight_layout()
plt.savefig('ecommerce_residuals.png')
plt.close()

print("✓ Diagnostics Completed! All project evaluation charts exported.")