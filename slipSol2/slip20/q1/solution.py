# Assignment5-Implement Ridge Regression, Lasso regression, ElasticNet model using  SPPU M.Sc. Computer Science Part-II Syllabus 2024-25 17 boston_houses.csv and take only ‘RM’ and ‘Price’ of the houses. divide the data as  training and testing data. Fit line using Ridge regression and to find price of a house if  it contains 5 rooms. and compare results.
# Source: https://nilambari-machinelearning.blogspot.com/2024/10/assignment5-implement-ridge-regression.html

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error
# Load the dataset
data = pd.read_csv('BostonHousing.csv')

# Select only 'RM' and 'Price'
data = data[['rm', 'price']]
# Split the data into training and testing sets
X = data[['rm']]
y = data['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Fit Ridge Regression
ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train, y_train)

# Predict on test set
y_pred_ridge = ridge_model.predict(X_test)

# Calculate Mean Squared Error
mse_ridge = mean_squared_error(y_test, y_pred_ridge)
# Fit Lasso Regression
lasso_model = Lasso(alpha=1.0)
lasso_model.fit(X_train, y_train)

# Predict on test set
y_pred_lasso = lasso_model.predict(X_test)

# Calculate Mean Squared Error
mse_lasso = mean_squared_error(y_test, y_pred_lasso)
# Fit ElasticNet Regression
elastic_net_model = ElasticNet(alpha=1.0,l1_ratio=0.5)
elastic_net_model.fit(X_train, y_train)

# Predict on test set
y_pred_elastic = elastic_net_model.predict(X_test)

# Calculate Mean Squared Error
mse_elastic = mean_squared_error(y_test, y_pred_elastic)
# Predict price for a house with 5 rooms
rooms = np.array([[5]])
predicted_price_ridge = ridge_model.predict(rooms)[0]
predicted_price_lasso = lasso_model.predict(rooms)[0]
predicted_price_elastic = elastic_net_model.predict(rooms)[0]
# Print results
print(f'Ridge Regression MSE: {mse_ridge}')
print(f'Lasso Regression MSE: {mse_lasso}')
print(f'ElasticNet Regression MSE: {mse_elastic}')

print(f'Predicted price for a house with 5 rooms:')
print(f'Ridge: ${predicted_price_ridge:.2f}')
print(f'Lasso: ${predicted_price_lasso:.2f}')
print(f'ElasticNet: ${predicted_price_elastic:.2f}')