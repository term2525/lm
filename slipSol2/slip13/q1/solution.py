# Assignment 18: Create RNN model and analyze the Google stock price dataset. Find out increasing or  decreasing trends of stock price for the next day.
# Source: https://nilambari-machinelearning.blogspot.com/2024/11/assignment-18-create-rnn-model-and.html

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, SimpleRNN, Dropout
import matplotlib.pyplot as plt

# Load the Google stock price dataset
data = pd.read_csv('Google Stock.csv')
stock_prices = data['Stock Price'].values.reshape(-1, 1)

# Normalize the stock prices
scaler = MinMaxScaler(feature_range=(0, 1))
stock_prices_normalized = scaler.fit_transform(stock_prices)

# Prepare the dataset
X, y = [], []
for i in range(len(stock_prices_normalized) - 1):
    X.append(stock_prices_normalized[i])
    y.append(stock_prices_normalized[i + 1])

X, y = np.array(X), np.array(y)

# Create the RNN model
model = Sequential()
model.add(SimpleRNN(50, activation='relu', input_shape=(1, 1)))
model.add(Dropout(0.2))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')

# Train the model
model.fit(X.reshape(-1, 1, 1), y, epochs=100, batch_size=32)

# Predict the next day's stock price
predicted_price = model.predict(stock_prices_normalized[-1].reshape(-1, 1, 1))
predicted_price = scaler.inverse_transform(predicted_price)

if predicted_price > stock_prices[-1]:
    print("The stock price is predicted to increase for the next day.")
else:
    print("The stock price is predicted to decrease for the next day.")