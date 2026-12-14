# Assignment3-Fit the simple linear regression and polynomial linear regression models to  Salary_positions.csv data. Find which one is more accurately fitting to the given data.  Also predict the salaries of level 11 and level 12 employees.
# Source: https://nilambari-machinelearning.blogspot.com/2024/10/assignment3-fit-simple-linear.html

# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error

# Load the dataset
file_path = 'Pos_Salaries.csv'
data = pd.read_csv(file_path)

# Explore the dataset
print("First 5 rows of the dataset:")
print(data.head())

# Extract features and target variable
X = data[['Level']]
y = data['Salary']

# Fit Simple Linear Regression model
linear_regressor = LinearRegression()
linear_regressor.fit(X, y)

# Fit Polynomial Regression model
poly_features = PolynomialFeatures(degree=4)  # You can adjust the degree
X_poly = poly_features.fit_transform(X)
poly_regressor = LinearRegression()
poly_regressor.fit(X_poly, y)

# Predict salaries of level 11 and level 12 employees using both models
levels = np.array([[11], [12]])
linear_pred = linear_regressor.predict(levels)
poly_pred = poly_regressor.predict(poly_features.transform(levels))

# Evaluate models' accuracy
y_pred_linear = linear_regressor.predict(X)
y_pred_poly = poly_regressor.predict(X_poly)
mse_linear = mean_squared_error(y, y_pred_linear)
mse_poly = mean_squared_error(y, y_pred_poly)

# Visualization
plt.scatter(X, y, color='red', label='Actual Data')
plt.plot(X, y_pred_linear, color='blue', label='Linear Regression')
plt.plot(X, y_pred_poly, color='green', label='Polynomial Regression (degree=4)')
plt.xlabel('Level')
plt.ylabel('Salary')
plt.title('Position Level vs Salary')
plt.legend()
plt.show()

print(f"Mean Squared Error - Linear Regression: {mse_linear}")
print(f"Mean Squared Error - Polynomial Regression: {mse_poly}")
print(f"Predicted Salaries (Linear Regression) for Level 11 and 12: {linear_pred}")
print(f"Predicted Salaries (Polynomial Regression) for Level 11 and 12: {poly_pred}")