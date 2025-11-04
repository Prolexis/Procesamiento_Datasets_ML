# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# ---------------------- #
# 🌸 PROCESAMIENTO IRIS  #
# ---------------------- #

st.set_page_config(page_title="Procesamiento Iris", page_icon="🌸", layout="centered")

st.title("🌸 Procesamiento del Dataset Iris")
st.write("""
**Objetivo:** Implementar un flujo completo de preprocesamiento y visualizar resultados.
""")

# 1️⃣ Cargar el dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target
df['target_name'] = df['target'].map(dict(enumerate(iris.target_names)))

st.subheader("1️⃣ Dataset original (primeras filas)")
st.dataframe(df.head())

st.divider()

# 2️⃣ Estandarización
st.subheader("2️⃣ Estandarización de las características (StandardScaler)")

scaler = StandardScaler()
features = iris.feature_names
X_scaled = scaler.fit_transform(df[features])
df_scaled = pd.DataFrame(X_scaled, columns=features)
df_scaled['target'] = df['target']
df_scaled['target_name'] = df['target_name']

st.success("✅ Estandarización completada.")
st.dataframe(df_scaled.head())

st.divider()

# 3️⃣ División en entrenamiento y prueba
st.subheader("3️⃣ División del dataset (70% entrenamiento, 30% prueba)")

X = df_scaled[features]
y = df_scaled['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

st.write("**Tamaño del conjunto de entrenamiento:**", X_train.shape)
st.write("**Tamaño del conjunto de prueba:**", X_test.shape)
st.success("✅ División completada correctamente")

st.divider()

# 4️⃣ Visualización: Sepal length vs Petal length
st.subheader("4️⃣ Gráfico: Distribución por clase (Sepal length vs Petal length)")

fig, ax = plt.subplots(figsize=(8, 6))
colors = ['tab:blue', 'tab:orange', 'tab:green']
markers = ['o', 's', 'D']

for i, cls in enumerate(iris.target_names):
    mask = df_scaled['target'] == i
    ax.scatter(
        df_scaled.loc[mask, 'sepal length (cm)'],
        df_scaled.loc[mask, 'petal length (cm)'],
        label=cls,
        alpha=0.8,
        marker=markers[i],
        edgecolor='k'
    )

ax.set_title("Sepal length vs Petal length (Iris) — estandarizado")
ax.set_xlabel("Sepal length (cm) [estandarizado]")
ax.set_ylabel("Petal length (cm) [estandarizado]")
ax.legend(title="Clase")
ax.grid(True)

st.pyplot(fig)

st.divider()

# 5️⃣ Estadísticas descriptivas
st.subheader("5️⃣ Estadísticas descriptivas del dataset estandarizado")
st.dataframe(df_scaled[features].describe().round(4))

st.success("✅ Flujo de preprocesamiento completado con éxito.")
