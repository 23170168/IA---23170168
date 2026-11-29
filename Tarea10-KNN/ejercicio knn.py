import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Cargar dataset (20,640 registros > 10,000 requeridos)
housing = fetch_california_housing(as_frame=True)
df = housing.frame

print(f"Total de registros: {len(df)}")
print(f"Características: {list(housing.feature_names)}\n")

# 2. Definir variables predictoras (X) y variable objetivo categórica (y)
# Clasificamos si el precio de la vivienda supera la mediana general
X = df[housing.feature_names]
mediana_precio = df["MedHouseVal"].median()
y = (df["MedHouseVal"] > mediana_precio).astype(int)  # 0: Precio Bajo/Medio, 1: Precio Alto

# 3. Dividir en conjunto de entrenamiento (80%) y prueba (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 4. Estandarizar características (indispensable en KNN para cálculo de distancias)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Buscar el mejor valor de K (probando valores impares del 1 al 21)
valores_k = range(1, 22, 2)
precisiones = []

for k in valores_k:
    knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    knn.fit(X_train_scaled, y_train)
    pred = knn.predict(X_test_scaled)
    precisiones.append(accuracy_score(y_test, pred))

mejor_k = valores_k[np.argmax(precisiones)]
print(f"Mejor valor de K encontrado: {mejor_k} (Accuracy: {max(precisiones):.4f})\n")

# 6. Entrenar modelo final con el mejor K y evaluar
modelo_knn = KNeighborsClassifier(n_neighbors=mejor_k, metric="euclidean")
modelo_knn.fit(X_train_scaled, y_train)
y_pred = modelo_knn.predict(X_test_scaled)

print("Matriz de Confusión:")
print(confusion_matrix(y_test, y_pred))
print("\nReporte de Clasificación:")
print(classification_report(y_test, y_pred, target_names=["Precio Bajo/Medio", "Precio Alto"]))

# 7. Graficar precisión según el valor de K
plt.figure(figsize=(8, 4))
plt.plot(valores_k, precisiones, marker="o", linestyle="-", color="#1f77b4")
plt.title("Precisión del clasificador KNN según el número de vecinos (K)")
plt.xlabel("Número de vecinos (K)")
plt.ylabel("Accuracy en prueba")
plt.xticks(valores_k)
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()