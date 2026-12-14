
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# 1. Creation du dataset
data = {
    "Client": ["C1", "C2", "C3", "C4", "C5",
               "C6", "C7", "C8", "C9", "C10"],
    "Age": [22, 25, 45, 42, 20, 50, 35, 38, 28, 48],
    "Revenus": [3000, 3500, 12000, 11000, 2500,
                15000, 7000, 8000, 4000, 13000],
    "Achats": [2, 3, 12, 10, 1, 15, 6, 7, 3, 13],
    "Depenses": [300, 450, 3000, 2500, 150,
                 4000, 1200, 1500, 500, 3500]
}

df = pd.DataFrame(data)

# 2. Exploration
print("Premieres lignes :")
print(df.head())

print("\nInformations :")
print(df.info())

print("\nStatistiques :")
print(df.describe())

# A TOI DE CONTINUER !
print(df.duplicated().sum())
print(df.isnull().sum())


features = df[["Revenus", "Achats", "Depenses"]]
scaler = StandardScaler()
X=scaler.fit_transform(features)
print(X)

model = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = model.fit_predict(X)
df["Cluster"] = clusters
print(df)

score = silhouette_score(X, clusters)
print("Silhouette Score:", score)

plt.scatter(df["Revenus"], df["Achats"], c=df["Cluster"], cmap="viridis", s=100)
plt.title("Segmentation des clients")
plt.xlabel("Revenus")
plt.ylabel("Achats")
plt.show()

profiles = df.groupby("Cluster")[["Revenus", "Achats", "Depenses"]].mean()
print("\nProfils des clusters :")
print(profiles)