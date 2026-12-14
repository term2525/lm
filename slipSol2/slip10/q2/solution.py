import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import LabelEncoder

# Load Iris dataset
iris = load_iris()

# Create DataFrame
df = pd.DataFrame(iris.data, columns=iris.feature_names)

# Add target (species) as categorical
df['species'] = iris.target_names[iris.target]

print("Original Dataset (with categorical species):")
print(df.head())

# Convert categorical values into numeric
le = LabelEncoder()
df['species_num'] = le.fit_transform(df['species'])

print("\nDataset after converting categorical values into numeric:")
print(df.head())

# Scatter Plot: Sepal Length vs Petal Length
plt.figure(figsize=(8, 6))
plt.scatter(
    df['sepal length (cm)'],
    df['petal length (cm)'],
    c=df['species_num'],
    cmap='viridis'
)

plt.title("Scatter Plot of Iris Dataset (Sepal Length vs Petal Length)")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.colorbar(label="Species (Encoded)")
plt.show()
