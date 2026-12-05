"""Página 3: Métricas de los 6 modelos y justificación de los elegidos."""

import pandas as pd
import streamlit as st

from entrenar import CARPETA_IMAGENES
from utilidades import GRAFICOS, cargar_metricas

metricas = cargar_metricas()
clasificacion, regresion = metricas["clasificacion"], metricas["regresion"]

st.title("📊 Métricas y justificación de los modelos")
st.write(
    "Cada modelo se entrenó con el **80%** de los datos y se evaluó con el **20%** restante. "
    "Además se usó **validación cruzada de 5 particiones**, que evalúa el modelo 5 veces con datos "
    "distintos; por eso el modelo elegido es el que tiene **mejor resultado en validación cruzada**."
)

def mostrar(nombre):
    """Gráfico seguido de lo que significa."""
    st.image(str(CARPETA_IMAGENES / f"{nombre}.png"))
    st.info(GRAFICOS[nombre])


st.subheader("Análisis exploratorio")
mostrar("eda_variables_objetivo")
mostrar("eda_estaciones")
mostrar("eda_estacionalidad")
mostrar("eda_correlacion")

tab_clf, tab_reg = st.tabs(["🚦 Clasificación", "🌫️ Regresión"])

with tab_clf:
    st.dataframe(pd.DataFrame(clasificacion["metricas"]), hide_index=True, width="stretch")
    mejor = clasificacion["metricas"][0]  # la tabla ya viene ordenada de mejor a peor
    st.success(
        f"**Modelo elegido: {mejor['Modelo']}.** Obtiene el mayor F1 en validación cruzada "
        f"({mejor['F1 (validación cruzada)']:.3f}) y acierta la categoría del {mejor['Accuracy']:.1%} de los días de prueba. "
        "Se usa F1 *macro* porque las categorías están desbalanceadas (la mayoría de días son «Moderada»), "
        "y así cada categoría cuenta lo mismo."
    )
    mostrar("clasificacion_metricas")
    mostrar("clasificacion_matrices_confusion")

with tab_reg:
    st.dataframe(pd.DataFrame(regresion["metricas"]), hide_index=True, width="stretch")
    mejor = regresion["metricas"][0]
    st.success(
        f"**Modelo elegido: {mejor['Modelo']}.** Explica el {mejor['R² (validación cruzada)']:.1%} de la "
        f"variación del PM2.5 (R² en validación cruzada) y se equivoca en promedio "
        f"{mejor['MAE (µg/m³)']:.1f} µg/m³ (MAE)."
    )
    mostrar("regresion_metricas")
    mostrar("regresion_real_vs_predicho")
