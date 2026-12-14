# Assignment6-Write a python program to Implement Decision Tree classifier model onData which is  extracted from images that were taken from genuine and forged banknote-like  specimens. (refer UCI dataset https://archive.ics.uci.edu/dataset/267/banknote+authentication)
# Source: https://nilambari-machinelearning.blogspot.com/2024/10/assignment6-write-python-program-to.html

# pip install pandas scikit-learn ucimlrepo
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn import tree
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Step 1: Load the dataset from UCI repository
banknote_authentication = fetch_ucirepo(id=267)
data = banknote_authentication.data.features
target = banknote_authentication.data.targets

# Step 2: Create a DataFrame
df = pd.DataFrame(data)
df['class'] = target

# Step 3: Split the dataset into features and target variable
X = df.iloc[:, :-1]  # Features (all columns except the last one)
y = df['class']      # Target variable (last column)

# Step 4: Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Create and train the Decision Tree classifier
dt_classifier = DecisionTreeClassifier(random_state=42)
dt_classifier=dt_classifier.fit(X_train, y_train)

# Step 6: Make predictions on the test set
y_pred = dt_classifier.predict(X_test)
tree.plot_tree(dt_classifier)
# Step 7: Evaluate the model's performance
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.2f}')