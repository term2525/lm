import pandas as pd

# Load the dataset
df = pd.read_csv('Housing_2.csv')

print("Original Dataset:")
print(df)

print("\nNull values in each column:")
print(df.isnull().sum())

# Remove rows containing null values
df_cleaned = df.dropna()

print("\nDataset after removing null values:")
print(df_cleaned)

print("\nNull values after removal:")
print(df_cleaned.isnull().sum())
