import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score

# Load the dataset
data = pd.read_csv('Salary_positions.csv')

print("First 5 rows of the dataset:")
print(data.head())

# Extract features and target variable
X = data[['Level']]
y = data['Salary']

# Fit Polynomial Regression model
poly_features = PolynomialFeatures(degree=4)
X_poly = poly_features.fit_transform(X)
poly_regressor = LinearRegression()
poly_regressor.fit(X_poly, y)

# Predict salaries for level 11 and level 12 employees
levels = pd.DataFrame([[11], [12]], columns=['Level'])
poly_pred = poly_regressor.predict(poly_features.transform(levels))

# Evaluate model accuracy
y_pred_poly = poly_regressor.predict(X_poly)
mse_poly = mean_squared_error(y, y_pred_poly)
r2_poly = r2_score(y, y_pred_poly)

print(f"Mean Squared Error - Polynomial Regression: {mse_poly}")
print(f"R2 Score - Polynomial Regression: {r2_poly}")
print(f"Predicted Salaries (Polynomial Regression) for Level 11 and 12: {poly_pred}")

# Visualization
plt.scatter(X, y, color='red', label='Actual Data')
plt.plot(X, y_pred_poly, color='green', label='Polynomial Regression (degree=4)')
plt.xlabel('Level')
plt.ylabel('Salary')
plt.title('Position Level vs Salary (Polynomial Regression)')
plt.legend()
plt.show()
