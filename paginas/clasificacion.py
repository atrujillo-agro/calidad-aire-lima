"""Página 1: Clasificación — ¿cómo estará la calidad del aire? (Buena / Moderada / Mala)"""

import pandas as pd
import streamlit as st

from utilidades import RECOMENDACIONES, cargar_metricas, cargar_modelos, datos_de_referencia, formulario_condiciones

modelos = cargar_modelos("clasificacion")
mejor = cargar_metricas()["clasificacion"]["mejor_modelo"]

st.title("🚦 Pronóstico de la calidad del aire")
st.write(
    "Ingrese la estación, la fecha y el clima esperado. Los modelos de **clasificación** predicen la "
    "categoría del **Índice de Calidad del Aire (INCA)** para el PM2.5: **Buena**, **Moderada** o **Mala**."
)

with st.form("formulario_clasificacion"):
    entrada = formulario_condiciones(datos_de_referencia())
    enviado = st.form_submit_button("Predecir", type="primary", width="stretch")

if enviado:
    # Resultado del mejor modelo, con la probabilidad de cada categoría
    modelo = modelos[mejor]
    categoria = modelo.predict(entrada)[0]
    probabilidades = pd.Series(modelo.predict_proba(entrada)[0], index=modelo.classes_)

    st.divider()
    mostrar = {"Buena": st.success, "Moderada": st.warning, "Mala": st.error}[categoria]
    mostrar(f"### Calidad del aire: {categoria}\n{RECOMENDACIONES[categoria]}")
    st.caption(f"Modelo usado: {mejor} (el mejor según las métricas).")

    col1, col2 = st.columns(2)
    with col1:
        st.write("**Probabilidad de cada categoría**")
        st.bar_chart(probabilidades * 100, horizontal=True, y_label="%")
    with col2:
        st.write("**Comparación con los demás modelos**")
        st.dataframe(
            pd.DataFrame({"Modelo": nombre, "Predicción": m.predict(entrada)[0]} for nombre, m in modelos.items()),
            hide_index=True,
            width="stretch",
        )
