# Assignment 7 - Classify the iris flowers dataset using SVM and find out the flower type depending on  the given input data like sepal length, sepal width, petal length and petal width Find  accuracy of all SVM kernels.
# Source: https://nilambari-machinelearning.blogspot.com/2024/10/assignment-7-classify-iris-flowers.html

import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt

# Step 1: Load the Iris dataset
iris = datasets.load_iris()
X = iris.data  # Features: sepal length, sepal width, petal length, petal width
y = iris.target  # Target: flower type (0, 1, 2)

# Step 2: Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Define SVM kernels to evaluate
kernels = ['linear', 'poly', 'rbf', 'sigmoid']
accuracies = {}

# Step 4: Train and evaluate SVM with different kernels
for kernel in kernels:
    # Create SVM model with the specified kernel
    svm_model = SVC(kernel=kernel)
    svm_model.fit(X_train, y_train)  # Train the model

    # Make predictions on the test set
    y_pred = svm_model.predict(X_test)

    # Calculate accuracy and store it
    accuracy = accuracy_score(y_test, y_pred)
    accuracies[kernel] = accuracy

    # Print evaluation metrics
    print(f"Kernel: {kernel}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print(f'Accuracy: {accuracy:.2f}\n')

# Step 5: Visualize accuracies for different kernels
plt.bar(accuracies.keys(), accuracies.values())
plt.title('SVM Kernel Accuracy Comparison')
plt.xlabel('Kernel Type')
plt.ylabel('Accuracy')
plt.ylim(0, 1)
plt.show()