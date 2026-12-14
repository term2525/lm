# Assignment 2- Use dataset crash.csv is an accident survivor’s dataset portal for USA hosted by  data.gov. The dataset contains passengers age and speed of vehicle (mph) at the time  of impact and fate of passengers (1 for survived and 0 for not survived) after a crash.  use logistic regression to decide if the age and speed can predict the survivability of  the passengers.
# Source: https://nilambari-machinelearning.blogspot.com/2024/10/assignment-2-use-dataset-crashcsv-is.html

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 1: Load the dataset
data = pd.read_csv('crash.csv')

# Step 2: Data Preprocessing
# Assume 'age', 'speed', and 'fate' are the relevant columns
data = data[['age', 'speed', 'fate']].dropna()  # Drop rows with missing values

# Step 3: Feature Selection
X = data[['age', 'speed']]  # Features
y = data['fate']  # Target variable

# Step 4: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Model Training
model = LogisticRegression()
model.fit(X_train, y_train)

# Step 6: Model Evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred)
new=[[60,60],[55,170]]
y_new=model.predict(new)
print(y_new)
print('Accuracy: {accuracy}')
print('Confusion Matrix:')
print(conf_matrix)
print('Classification Report:')
print(class_report)