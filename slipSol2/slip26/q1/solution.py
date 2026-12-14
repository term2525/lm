# Assignment 8 - Create KNN model on Indian diabetes patient’s database and predict whether a new  patient is diabetic (1) or not (0). Find optimal value of K.
# Source: https://nilambari-machinelearning.blogspot.com/2024/10/assignment-8-create-knn-model-on-indian.html

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
# Load the dataset
url = 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv'
column_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
data = pd.read_csv(url, header=None, names=column_names)
# Check for missing values
data.replace(0, np.nan, inplace=True)
data.fillna(data.mean(), inplace=True)

# Split the dataset into features and target variable
X = data.iloc[:, :-1]  # Features
y = data.iloc[:, -1]   # Target variable

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
# Define the model
knn = KNeighborsClassifier()

# Set up the parameter grid for K values
param_grid = {'n_neighbors': np.arange(1, 31)}

# Use GridSearchCV to find the best K value
grid_search = GridSearchCV(knn, param_grid, cv=5)
grid_search.fit(X_train, y_train)

# Get the best parameters and score
best_k = grid_search.best_params_['n_neighbors']
best_score = grid_search.best_score_

print(f'Optimal K: {best_k}')
print(f'Best Cross-Validation Score: {best_score}')
# Train the model with optimal K value
knn_optimal = KNeighborsClassifier(n_neighbors=best_k)
knn_optimal.fit(X_train, y_train)

# Make predictions on the test set
y_pred = knn_optimal.predict(X_test)
# Evaluate the model's performance
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy}')
# Plotting accuracy for different values of K
k_values = np.arange(1, 31)
scores = []

for k in k_values:
    knn_k = KNeighborsClassifier(n_neighbors=k)
    knn_k.fit(X_train, y_train)
    scores.append(knn_k.score(X_test, y_test))

plt.figure(figsize=(10, 6))
plt.plot(k_values, scores, marker='o')
plt.title('K Value vs. Accuracy')
plt.xlabel('Number of Neighbors (K)')
plt.ylabel('Accuracy')
plt.xticks(k_values)
plt.grid()
plt.show()