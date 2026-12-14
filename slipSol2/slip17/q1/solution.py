# Assignment 14: Implement Ensemble ML algorithm on Pima Indians Diabetes Database with bagging  (random forest), boosting, voting and Stacking methods and display analysis  accordingly. Compare result.
# Source: https://nilambari-machinelearning.blogspot.com/2024/11/assignment-14-implement-ensemble-ml.html

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

# Load the diabetes dataset

data = pd.read_csv('diabetes.csv')

# Prepare the data (features and target)
X = data.drop('Outcome', axis=1)
y = data['Outcome']

# Standardize features for better performance
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Define models for ensemble methods
# 1. Bagging using Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

# 2. Boosting using AdaBoost
ada = AdaBoostClassifier(n_estimators=100, random_state=42)
ada.fit(X_train, y_train)
ada_pred = ada.predict(X_test)

# 3. Voting Classifier (hard voting)
log_clf = LogisticRegression(random_state=42)
svc_clf = SVC(probability=True, random_state=42)
dt_clf = DecisionTreeClassifier(random_state=42)

voting_clf = VotingClassifier(estimators=[
    ('lr', log_clf),
    ('svc', svc_clf),
    ('dt', dt_clf)
], voting='hard')

voting_clf.fit(X_train, y_train)
voting_pred = voting_clf.predict(X_test)

# 4. Stacking Classifier
stacking_clf = StackingClassifier(
    estimators=[
        ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
        ('ada', AdaBoostClassifier(n_estimators=100, random_state=42)),
        ('svc', SVC(probability=True, random_state=42))
    ],
    final_estimator=LogisticRegression()
)

stacking_clf.fit(X_train, y_train)
stacking_pred = stacking_clf.predict(X_test)

# Function to calculate and display metrics
def evaluate_model(y_true, y_pred, model_name):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    print(f"{model_name}:\n Accuracy: {accuracy:.2f}, Precision: {precision:.2f}, Recall: {recall:.2f}, F1 Score: {f1:.2f}\n")

# Display the evaluation metrics for each model
evaluate_model(y_test, rf_pred, 'Random Forest (Bagging)')
evaluate_model(y_test, ada_pred, 'AdaBoost (Boosting)')
evaluate_model(y_test, voting_pred, 'Voting Classifier')
evaluate_model(y_test, stacking_pred, 'Stacking Classifier')