# Assignment 16: Create an ANN and train it on house price dataset classify the house price is above  average or below average.
# Source: https://nilambari-machinelearning.blogspot.com/2024/11/assignment-16-create-ann-and-train-it.html

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Step 1: Load the dataset (replace with the path to your dataset)
# Replace with the actual file path
data = pd.read_csv('BostonHousing.csv')

# Step 2: Preprocess the data
# Assume the target variable is named 'Price' and we want to classify it as 'Above_Average' or 'Below_Average'
# Calculate the average price
average_price = data['price'].mean()

# Create a new target column 'Price_Category'
# 1 if the price is above average, 0 if below average
data['Price_Category'] = np.where(data['price'] > average_price, 1, 0)

# Drop the original 'Price' column
data = data.drop('price', axis=1)

# Handle categorical variables if any using one-hot encoding
# data = pd.get_dummies(data)  # Uncomment this line if there are categorical variables

# Split the data into features (X) and target (y)
X = data.drop('Price_Category', axis=1)
y = data['Price_Category']

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize the feature data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 3: Create and compile the ANN model
model = Sequential()
model.add(Dense(units=64, activation='relu', input_shape=(X_train.shape[1],)))  # Hidden layer
model.add(Dense(units=32, activation='relu'))  # Hidden layer
model.add(Dense(units=1, activation='sigmoid'))  # Output layer for binary classification

# Compile the model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Step 4: Train the model
history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_data=(X_test, y_test))

# Step 5: Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")

# Optional: Plot training history
import matplotlib.pyplot as plt

# Plot training & validation accuracy values
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['Train', 'Test'], loc='upper left')
plt.show()

# Plot training & validation loss values
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Test'], loc='upper left')
plt.show()