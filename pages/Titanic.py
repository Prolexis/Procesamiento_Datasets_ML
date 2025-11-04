# -*- coding: utf-8 -*-
import io
import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import csv

# ---------------------- #
# 🚢 PROCESAMIENTO TITANIC #
# ---------------------- #

st.set_page_config(page_title="Procesamiento Titanic", page_icon="🚢", layout="centered")

st.title("🚢 Procesamiento del Dataset Titanic")
st.write("""
**Objetivo:** Preparar los datos para un modelo que prediga la supervivencia de los pasajeros.  
El script limpia, codifica y estandariza automáticamente el dataset del Titanic.
""")

# --- SUBIR ARCHIVO ---
uploaded_file = st.file_uploader("📂 Sube el archivo `titanic.csv` (disponible en Kaggle o Seaborn)", type=["csv"])

if uploaded_file is not None:
    # --- 1️⃣ CARGA DEL DATASET ---
    try:
        df = pd.read_csv(uploaded_file, sep=None, engine="python")  # detecta ',' o ';'
    except Exception:
        df = pd.read_csv(uploaded_file)

    # limpiar nombres de columnas (por si vienen con espacios o comillas)
    df.columns = df.columns.str.strip().str.replace('"', '').str.replace("'", '')
    st.subheader("1️⃣ Vista inicial del dataset")
    st.dataframe(df.head())

    st.divider()

    # --- 2️⃣ EXPLORACIÓN INICIAL ---
    st.subheader("2️⃣ Exploración inicial de datos")

    buffer = io.StringIO()
    df.info(buf=buffer)
    info_str = buffer.getvalue()

    with st.expander("📋 Información general del DataFrame"):
        st.text(info_str)

    st.write("📈 **Descripción estadística (numérica):**")
    st.dataframe(df.describe())

    st.write("🔍 **Valores nulos por columna:**")
    st.dataframe(df.isnull().sum())

    st.divider()

    # --- 3️⃣ LIMPIEZA DE DATOS ---
    st.subheader("3️⃣ Limpieza de datos")

    st.write("🧹 Eliminando columnas irrelevantes (`Name`, `Ticket`, `Cabin`)...")
    df.drop(columns=["Name", "Ticket", "Cabin"], inplace=True, errors="ignore")

    # Rellenar valores nulos
    st.write("🔧 Rellenando valores nulos...")
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype in ['float64', 'int64']:
                df[col].fillna(df[col].mean(), inplace=True)
            else:
                df[col].fillna(df[col].mode()[0], inplace=True)

    st.success("✅ Valores nulos manejados correctamente")
    st.dataframe(df.head())

    st.divider()

    # --- 4️⃣ CODIFICACIÓN DE VARIABLES CATEGÓRICAS ---
    st.subheader("4️⃣ Codificación de variables categóricas")

    if "Sex" in df.columns:
        st.write("🧍‍♂️ Codificando `Sex` → 0 = male, 1 = female")
        df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    if cat_cols:
        st.write("🎯 Aplicando One-Hot Encoding a:", cat_cols)
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    else:
        st.info("ℹ️ No hay columnas categóricas de tipo texto para codificar.")

    st.success("✅ Codificación completada")
    st.dataframe(df.head())

    st.divider()

    # --- 5️⃣ NORMALIZACIÓN / ESTANDARIZACIÓN ---
    st.subheader("5️⃣ Estandarización de variables numéricas")

    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    cols_to_scale = [c for c in ["Age", "Fare"] if c in numeric_cols]

    if cols_to_scale:
        scaler = StandardScaler()
        df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
        st.success(f"✅ Columnas estandarizadas: {cols_to_scale}")
        st.dataframe(df[cols_to_scale].head())
    else:
        st.warning("⚠️ No se encontraron columnas numéricas 'Age' o 'Fare' para estandarizar.")

    st.divider()

    # --- 6️⃣ DIVISIÓN DE DATOS ---
    st.subheader("6️⃣ División en entrenamiento y prueba")

    if "Survived" in df.columns:
        X = df.drop("Survived", axis=1)
        y = df["Survived"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )

        st.success("✅ Datos procesados y divididos correctamente")
        st.write("**Tamaño de X_train:**", X_train.shape)
        st.write("**Tamaño de X_test:**", X_test.shape)
        st.write("**Tamaño de y_train:**", y_train.shape)
        st.write("**Tamaño de y_test:**", y_test.shape)

        st.divider()
        st.subheader("📊 Primeras 5 filas del dataset procesado")
        st.dataframe(df.head())

        # --- OPCIÓN DE DESCARGA ---
        st.divider()
        st.subheader("💾 Descargar dataset procesado")

        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        st.download_button(
            label="⬇️ Descargar CSV procesado",
            data=csv_buffer.getvalue(),
            file_name="titanic_procesado.csv",
            mime="text/csv",
        )
    else:
        st.error("❌ La columna 'Survived' no se encontró en el dataset. Verifica el archivo CSV.")
else:
    st.info("⬆️ Por favor, sube el archivo `titanic.csv` para iniciar el procesamiento.")
