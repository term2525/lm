import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score

# Load the dataset
data = pd.read_csv('Housing_2.csv')
data = data.dropna()

print("First 5 rows of dataset:")
print(data.head())

# Extract feature and target variable
X = data[['area']]
y = data['price']

# Fit Polynomial Regression model
poly_features = PolynomialFeatures(degree=2)
X_poly = poly_features.fit_transform(X)
poly_regressor = LinearRegression()
poly_regressor.fit(X_poly, y)

# Predictions and evaluation
y_pred_poly = poly_regressor.predict(X_poly)
mse_poly = mean_squared_error(y, y_pred_poly)
r2_poly = r2_score(y, y_pred_poly)

print(f"Mean Squared Error - Polynomial Regression: {mse_poly}")
print(f"R2 Score - Polynomial Regression: {r2_poly}")

# Visualization
X_sorted = np.sort(X.values, axis=0)
X_sorted_df = pd.DataFrame(X_sorted, columns=['area'])
y_poly_curve = poly_regressor.predict(poly_features.transform(X_sorted_df))

plt.scatter(X, y, color='red', label='Actual Data')
plt.plot(X_sorted, y_poly_curve, color='green', label='Polynomial Regression (degree=2)')
plt.xlabel('Area')
plt.ylabel('Price')
plt.title('Polynomial Regression - House Price Prediction')
plt.legend()
plt.show()
