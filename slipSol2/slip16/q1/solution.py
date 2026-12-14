# Assignment 15: Create a two layered neural network with relu and sigmoid activation function.
# Source: https://nilambari-machinelearning.blogspot.com/2024/11/assignment-15-create-two-layered-neural.html

# pip install tensorflow
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Define the neural network
model = Sequential()

# Input layer and the first hidden layer with ReLU activation
model.add(Dense(units=64, activation='relu', input_shape=(2,)))

# Output layer with Sigmoid activation
model.add(Dense(units=1, activation='sigmoid'))

# Compile the model with a loss function, optimizer, and evaluation metric
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Print the model summary to see the architecture
model.summary()