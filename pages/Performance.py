# -*- coding: utf-8 -*-
import io
import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import seaborn as sns
import matplotlib.pyplot as plt

# --- CONFIGURACIÓN DE LA PÁGINA ---
st.set_page_config(page_title="🎓 Procesamiento Student-Mat", page_icon="🎓", layout="centered")
st.title("🎓 Procesamiento del Dataset Student-Mat")

st.write("""
**Objetivo:** Preparar los datos para un modelo que prediga la nota final (G3).
El script sigue los pasos clásicos de preprocesamiento de datos.
""")

# --- SUBIDA DEL ARCHIVO ---
uploaded_file = st.file_uploader("📂 Sube el archivo `student-mat.csv`", type=["csv"])

def find_column(df_cols, candidates):
    """Devuelve la primera columna cuyo nombre coincide (exacto o parcial) con alguno de los candidatos."""
    df_lc = [c.lower() for c in df_cols]
    for cand in candidates:
        cand_lc = cand.lower()
        for i, col in enumerate(df_lc):
            if col == cand_lc or cand_lc in col:
                return df_cols[i]
    return None

# --- PROCESAMIENTO PRINCIPAL ---
if uploaded_file is not None:
    # 1️⃣ CARGA DEL DATASET Y ANÁLISIS DE VARIABLES CATEGÓRICAS
    try:
        df = pd.read_csv(uploaded_file, sep=None, engine="python")  # Detecta ',' o ';'
    except Exception:
        df = pd.read_csv(uploaded_file)

    df.columns = df.columns.str.strip().str.replace('"', '').str.replace("'", '')

    st.subheader("1️⃣ Carga y análisis de variables")
    st.dataframe(df.head())
    st.write("🔎 Columnas detectadas:")
    st.code(list(df.columns))

    # Detección robusta de nombres de columnas (en inglés o español)
    age_col = find_column(df.columns, ["age", "edad"])
    abs_col = find_column(df.columns, ["absences", "ausencias"])
    g1_col = find_column(df.columns, ["G1", "g1", "nota1", "nota_1"])
    g2_col = find_column(df.columns, ["G2", "g2", "nota2", "nota_2"])
    g3_col = find_column(df.columns, ["G3", "g3", "final", "nota_final", "nota3"])

    st.write("🔹 Columnas clave detectadas:")
    st.write({
        "Edad": age_col,
        "Ausencias": abs_col,
        "G1": g1_col,
        "G2": g2_col,
        "G3": g3_col
    })

    st.write("📊 Variables categóricas encontradas:")
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    st.write(cat_cols)

    st.divider()

    # 2️⃣ ELIMINAR DUPLICADOS Y VALORES INCONSISTENTES
    st.subheader("2️⃣ Limpieza de datos")
    before = df.shape[0]
    df.drop_duplicates(inplace=True)
    after = df.shape[0]
    st.write(f"🧹 Duplicados eliminados: {before - after} (ahora {after} filas)")
    st.dataframe(df.isnull().sum())

    st.divider()

    # 3️⃣ APLICAR ONE-HOT ENCODING A VARIABLES CATEGÓRICAS
    st.subheader("3️⃣ Codificación de variables categóricas (One-Hot Encoding)")
    if g3_col in cat_cols:
        cat_cols.remove(g3_col)
    if cat_cols:
        df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)
        st.success("✅ Codificación completada")
    else:
        df_encoded = df.copy()
        st.info("ℹ️ No se detectaron columnas categóricas tipo texto.")
    st.write("Columnas después del encoding (muestra primeras 30):")
    st.write(df_encoded.columns.tolist()[:30])

    st.divider()

    # 4️⃣ NORMALIZACIÓN DE VARIABLES NUMÉRICAS
    st.subheader("4️⃣ Normalización de variables numéricas")
    numeric_cols_found = [c for c in [age_col, abs_col, g1_col, g2_col] if c is not None and c in df_encoded.columns]

    if numeric_cols_found:
        for c in numeric_cols_found:
            df_encoded[c] = pd.to_numeric(df_encoded[c], errors='coerce')
            if df_encoded[c].isna().sum() > 0:
                df_encoded[c].fillna(df_encoded[c].mean(), inplace=True)

        scaler = StandardScaler()
        df_encoded[numeric_cols_found] = scaler.fit_transform(df_encoded[numeric_cols_found])
        st.success(f"✅ Columnas normalizadas: {numeric_cols_found}")
        st.dataframe(df_encoded[numeric_cols_found].head())
    else:
        st.warning("⚠️ No se encontraron columnas numéricas esperadas para normalizar.")

    st.divider()

    # 5️⃣ SEPARAR X (CARACTERÍSTICAS) E y (OBJETIVO)
    st.subheader("5️⃣ Separación de variables X e y")
    if g3_col is None:
        st.error("❌ No se pudo detectar la columna objetivo 'G3'. Revisa el CSV.")
        st.stop()

    y = df_encoded[g3_col] if g3_col in df_encoded.columns else df[g3_col]
    X = df_encoded.drop(columns=[g3_col], errors='ignore')

    st.write("Características (X):", X.shape)
    st.write("Objetivo (y):", y.shape)

    st.divider()

    # 6️⃣ DIVISIÓN EN ENTRENAMIENTO Y PRUEBA
    st.subheader("6️⃣ División de datos (80% entrenamiento / 20% prueba)")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    st.success("✅ División completada correctamente")
    st.write("X_train:", X_train.shape)
    st.write("X_test:", X_test.shape)
    st.write("y_train:", y_train.shape)
    st.write("y_test:", y_test.shape)

    st.divider()

    # 📊 RETO ADICIONAL: CORRELACIÓN ENTRE NOTAS
    st.subheader("📊 Reto adicional: Correlación entre G1, G2 y G3")
    corr_cols = [c for c in [g1_col, g2_col, g3_col] if c is not None and c in df.columns]
    if len(corr_cols) == 3:
        corr = df[corr_cols].corr()
        st.dataframe(corr)
        fig, ax = plt.subplots()
        sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax)
        st.pyplot(fig)
    else:
        st.warning(f"⚠️ No hay suficientes columnas (G1, G2, G3) para calcular correlación. Detectadas: {corr_cols}")

    st.divider()
    st.subheader("Primeras 5 filas del conjunto de entrenamiento (X_train):")
    st.dataframe(X_train.head())

else:
    st.info("⬆️ Por favor, sube el archivo `student-mat.csv` para iniciar el procesamiento.")
