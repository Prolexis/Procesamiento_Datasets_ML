# -*- coding: utf-8 -*-
import streamlit as st
import time
# ---------------------- #
# 🧠 CONFIGURACIÓN BASE
# ---------------------- #
st.set_page_config(
    page_title="Procesamiento de Datasets en Machine Learning",
    page_icon="🧠",
    layout="centered"
)

# ---------------------- #
# 🎨 ESTILO GLOBAL (Modo Oscuro Elegante)
# ---------------------- #
st.markdown("""
    <style>
    body {
        background-color: #0e1117;
        color: #fafafa;
    }
    .stApp {
        background-color: #0e1117;
    }
    h1, h2, h3, h4, h5 {
        color: #f8f9fa !important;
    }
    hr {
        border: 1px solid #30363d;
    }
    .stDataFrame {
        background-color: #161b22;
        border-radius: 10px;
        padding: 10px;
    }
    .css-1v3fvcr, .css-1cpxqw2 {
        background-color: #161b22 !important;
        color: #fff !important;
    }
    .stDownloadButton button {
        background-color: #238636 !important;
        color: white !important;
        border-radius: 8px;
        border: none;
    }
    .stButton>button {
        background-color: #238636 !important;
        color: white !important;
        border-radius: 8px;
        border: none;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #2ea043 !important;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------- #
# 🧩 CABECERA PRINCIPAL
# ---------------------- #
st.title("🧠 Procesamiento de Datasets en Machine Learning")

st.markdown("""
## 📘 Actividad Individual  
**Autor:** *Sánchez Enríquez Cristhian Alexis*  
**Curso:** *Sistemas Inteligentes / Machine Learning*  

---

### 🎯 **Objetivo General**
Implementar y comparar el flujo completo de **preprocesamiento de datos** en tres datasets reales,
aplicando técnicas de limpieza, codificación, normalización y visualización para su posterior uso en modelos de *Machine Learning*.

---

### 📊 **Datasets incluidos**
| Dataset | Descripción | Objetivo |
|----------|--------------|-----------|
| 🚢 **Titanic** | Pasajeros del Titanic | Predicción de supervivencia |
| 🎓 **Student Performance** | Notas de estudiantes | Predicción del rendimiento final |
| 🌸 **Iris** | Medidas de flores | Clasificación de especies |

---

### ⚙️ **Etapas del procesamiento**
1️⃣ **Carga del dataset**  
2️⃣ **Exploración inicial**  
3️⃣ **Limpieza y tratamiento de valores nulos**  
4️⃣ **Codificación de variables categóricas**  
5️⃣ **Normalización / estandarización**  
6️⃣ **División en entrenamiento y prueba**  
7️⃣ **Visualización y conclusiones**

---

💡 **Instrucciones:**  
Usa el **menú lateral izquierdo** para seleccionar un dataset y visualizar su procesamiento completo paso a paso.  
Cada módulo ejecuta su propio flujo de análisis y gráficos interactivos.
""")

# ---------------------- #
# 🔄 ANIMACIÓN DE CARGA
# ---------------------- #
with st.spinner("🔄 Cargando aplicación..."):
    time.sleep(1.5)
st.success("✅ Aplicación inicializada correctamente.")

st.divider()

# ---------------------- #
# 🎨 PIE DE PÁGINA
# ---------------------- #
st.markdown("""
---
👨‍💻 **Desarrollado por:** *Cristhian Alexis Sánchez Enríquez*  
📅 **Año:** 2025  
🏫 *Proyecto académico – Sistemas Inteligentes*
""")
