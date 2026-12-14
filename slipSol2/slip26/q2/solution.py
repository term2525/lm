# Assignment 13: Use Apriori algorithm on groceries dataset to find which items are brought together.  Use minimum support =0.25
# Source: https://nilambari-machinelearning.blogspot.com/2024/11/assignment-13-use-apriori-algorithm-on.html

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

# Step 1: Load the dataset
# Assume the dataset is in a transaction format where each row is a list of items bought together
# For simplicity, let's create a small example dataset in code

data = {
    'TransactionID': [1, 2, 3, 4, 5, 6],
    'Items': [
        ['milk', 'bread', 'butter'],
        ['bread', 'butter'],
        ['milk', 'bread'],
        ['butter', 'milk'],
        ['bread', 'butter', 'milk'],
        ['butter', 'milk']
    ]
}

# Converting the dataset into a DataFrame
df = pd.DataFrame(data)

# Step 2: Preprocess the data
# Convert the list of items per transaction into a one-hot encoded DataFrame
df_expanded = df['Items'].str.join('|').str.get_dummies()

# Step 3: Apply Apriori Algorithm
# Set minimum support to 0.25
frequent_itemsets = apriori(df_expanded, min_support=0.25, use_colnames=True)

# Step 4: Generate association rules
rules = association_rules(frequent_itemsets, metric="support", min_threshold=0.25)

# Step 5: Print the frequent itemsets and association rules
print("Frequent Itemsets:")
print(frequent_itemsets)

print("\nAssociation Rules:")
print(rules)

# Optional: Visualize the rules
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 6))
sns.scatterplot(x='support', y='confidence', size='lift', data=rules, legend=False, sizes=(20, 200))
plt.title('Support vs Confidence')
plt.xlabel('Support')
plt.ylabel('Confidence')
plt.show()