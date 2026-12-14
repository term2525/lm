import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score

# Load Boston Housing dataset
data = pd.read_csv('BostonHousing.csv')

print("First 5 rows of dataset:")
print(data.head())

# Select feature and target variable
X = data[['rm']]
y = data['price']

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit Polynomial Linear Regression model (degree = 2)
poly_features = PolynomialFeatures(degree=2)
X_train_poly = poly_features.fit_transform(X_train)
X_test_poly = poly_features.transform(X_test)

poly_regressor = LinearRegression()
poly_regressor.fit(X_train_poly, y_train)

# Predict on test set
y_pred = poly_regressor.predict(X_test_poly)

# Evaluate model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"\nMean Squared Error (Polynomial Degree 2): {mse:.4f}")
print(f"R2 Score: {r2:.4f}")

# Visualization
X_sorted = np.sort(X.values, axis=0)
X_sorted_df = pd.DataFrame(X_sorted, columns=['rm'])
y_poly_curve = poly_regressor.predict(poly_features.transform(X_sorted_df))

plt.scatter(X, y, color='red', label='Actual Data')
plt.plot(X_sorted, y_poly_curve, color='blue', label='Polynomial Regression (degree=2)')
plt.xlabel('Average Number of Rooms (RM)')
plt.ylabel('House Price')
plt.title('Polynomial Regression on Boston Housing Dataset')
plt.legend()
plt.show()
