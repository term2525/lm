import pandas as pd

data = {
    'Name': ['Amit', 'Riya', 'Jhon', 'Sneha', 'Rahul'],
    'Age': [20, 21, None, 22, 20],
    'Marks': [85, None, 78, 90, None],
    'City': ['Pune', 'Mumbai', 'Pune', None, 'Mumbai'],
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df)

print("\nNull Values Count:")
print(df.isnull().sum())

# Drop rows with missing values
df_cleaned = df.dropna()

print("\nDataset after Deleting rows with missing values:")
print(df_cleaned)
