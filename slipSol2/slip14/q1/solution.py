# Assignment 17: Create a CNN model and train it on mnist handwritten digit dataset. Using model find  out the digit written by a hand in a given image. Import mnist dataset from tensorflow.keras.datasets
# Source: https://nilambari-machinelearning.blogspot.com/2024/11/assignment-17-create-cnn-model-and.html

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt

# Step 1: Load the MNIST dataset
from tensorflow.keras.datasets import mnist

(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Step 2: Preprocess the data
# Reshape the data to include the channel dimension (28x28 images with 1 channel for grayscale)
X_train = X_train.reshape((X_train.shape[0], 28, 28, 1))
X_test = X_test.reshape((X_test.shape[0], 28, 28, 1))

# Normalize the data to the range [0, 1]
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

# Convert labels to one-hot encoding
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# Step 3: Create the CNN model
model = Sequential()

# Add convolutional and pooling layers
model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

# Flatten the output of the convolutional layers
model.add(Flatten())

# Add dense layers (fully connected)
model.add(Dense(128, activation='relu'))
model.add(Dense(10, activation='softmax'))  # 10 output neurons for 10 digit classes

# Step 4: Compile the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Step 5: Train the model
history = model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test))

# Step 6: Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")

# Optional: Plot training history
plt.plot(history.history['accuracy'], label='train accuracy')
plt.plot(history.history['val_accuracy'], label='validation accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Model Accuracy')
plt.show()

# Step 7: Predict a digit from a given image
def predict_digit(image):
    """
    Takes a preprocessed image and returns the predicted digit.
    """
    image = image.reshape(1, 28, 28, 1)  # Reshape to match input shape
    image = image.astype('float32') / 255.0  # Normalize the image
    prediction = model.predict(image)
    return np.argmax(prediction)  # Returns the class with the highest probability

# Test the model with an example from the test set
example_index = 0  # Change this index to test with different images
plt.imshow(X_test[example_index].reshape(28, 28), cmap='gray')
plt.title(f"True Label: {np.argmax(y_test[example_index])}")
plt.show()

predicted_digit = predict_digit(X_test[example_index])
print(f"Predicted Digit: {predicted_digit}")