import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load the dataset
data = pd.read_csv('Housing_2.csv')

print("Original Dataset:")
print(data)

# Find all null values in the dataset and remove them
print("\nNull values in each column:")
print(data.isnull().sum())

data = data.dropna()

print("\nNull values after removal:")
print(data.isnull().sum())

# Simple Linear Regression using 'area' to predict 'price'
X = data[['area']]
y = data['price']

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the Simple Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nMean Squared Error:", mse)
print("R2 Score:", r2)
print("Predicted Prices:", y_pred)
print("Actual Prices:", y_test.values)

# Predict house price for a given area
new_area = pd.DataFrame([[8000]], columns=['area'])
predicted_price = model.predict(new_area)
print(f"Predicted Price for area 8000 sq.ft: {predicted_price[0]:.2f}")

# Visualization
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, model.predict(X), color='red', label='Regression Line')
plt.xlabel('Area')
plt.ylabel('Price')
plt.title('Simple Linear Regression - House Price Prediction')
plt.legend()
plt.show()
