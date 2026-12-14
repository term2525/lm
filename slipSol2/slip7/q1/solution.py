import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load the dataset
data = pd.read_csv('Salary_positions.csv')

print("First 5 rows of the dataset:")
print(data.head())

# Extract features and target variable
X = data[['Level']]
y = data['Salary']

# Fit Simple Linear Regression model
linear_regressor = LinearRegression()
linear_regressor.fit(X, y)

# Predict salaries for level 11 and level 12 employees
levels = pd.DataFrame([[11], [12]], columns=['Level'])
linear_pred = linear_regressor.predict(levels)

# Evaluate model accuracy
y_pred_linear = linear_regressor.predict(X)
mse_linear = mean_squared_error(y, y_pred_linear)
r2_linear = r2_score(y, y_pred_linear)

print(f"Mean Squared Error - Linear Regression: {mse_linear}")
print(f"R2 Score - Linear Regression: {r2_linear}")
print(f"Predicted Salaries (Linear Regression) for Level 11 and 12: {linear_pred}")

# Visualization
plt.scatter(X, y, color='red', label='Actual Data')
plt.plot(X, y_pred_linear, color='blue', label='Simple Linear Regression')
plt.xlabel('Level')
plt.ylabel('Salary')
plt.title('Position Level vs Salary (Simple Linear Regression)')
plt.legend()
plt.show()
