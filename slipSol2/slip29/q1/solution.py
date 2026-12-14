# Assignment 10 - Take iris flower dataset and reduce 4D data to 2D data using PCA. Then train the  model and predict new flower with given measurements.
# Source: https://nilambari-machinelearning.blogspot.com/2024/10/assignment-10-take-iris-flower-dataset.html

# Import necessary libraries
import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Load the Iris dataset
iris = datasets.load_iris()
X = iris.data  # Features (4D)
y = iris.target  # Labels (Setosa, Versicolour, Virginica)

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA to reduce 4D data to 2D
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=42)

# Train a Logistic Regression model on the reduced data
model = LogisticRegression()
model.fit(X_train, y_train)

# Predict on the test set and calculate accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy of the model: {accuracy * 100:.2f}%')

# Function to predict a new flower based on given measurements
def predict_new_flower(new_measurements):
    # Standardize the new measurements
    new_measurements_scaled = scaler.transform([new_measurements])

    # Apply PCA to reduce the new measurements to 2D
    new_measurements_pca = pca.transform(new_measurements_scaled)

    # Predict the class
    prediction = model.predict(new_measurements_pca)
    return iris.target_names[prediction][0]

# New flower measurements (example: [sepal length, sepal width, petal length, petal width])
new_flower = [5.1, 3.5, 1.4, 0.2]
predicted_class = predict_new_flower(new_flower)
print(f'The predicted class for the new flower is: {predicted_class}')