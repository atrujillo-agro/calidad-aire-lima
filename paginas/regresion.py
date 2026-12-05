"""Página 2: Regresión — ¿cuánto PM2.5 habrá en el aire? (µg/m³)"""

import pandas as pd
import streamlit as st

from entrenar import ECA_PM25
from utilidades import cargar_metricas, cargar_modelos, datos_de_referencia, formulario_condiciones

modelos = cargar_modelos("regresion")
mejor = cargar_metricas()["regresion"]["mejor_modelo"]

st.title("🌫️ Pronóstico de la concentración de PM2.5")
st.write(
    "Ingrese la estación, la fecha y el clima esperado. Los modelos de **regresión** estiman la "
    "concentración promedio de **PM2.5** del día, en microgramos por metro cúbico (µg/m³)."
)

with st.form("formulario_regresion"):
    entrada = formulario_condiciones(datos_de_referencia())
    enviado = st.form_submit_button("Predecir", type="primary", width="stretch")

if enviado:
    pm25 = modelos[mejor].predict(entrada)[0]

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.metric(f"PM2.5 estimado ({mejor})", f"{pm25:.1f} µg/m³")
        # ECA: límite legal diario de PM2.5 en el Perú (D.S. N° 003-2017-MINAM)
        if pm25 > ECA_PM25:
            st.error(f"Supera el Estándar de Calidad Ambiental (ECA) de {ECA_PM25} µg/m³.")
        else:
            st.success(f"Está por debajo del Estándar de Calidad Ambiental (ECA) de {ECA_PM25} µg/m³.")
        st.caption(f"Valor INCA = PM2.5 × 100 / 25 = **{pm25 * 100 / 25:.0f}** (0–50 buena, 51–100 moderada, más de 100 mala).")
    with col2:
        st.write("**Comparación con los demás modelos**")
        st.dataframe(
            pd.DataFrame({"Modelo": nombre, "PM2.5 (µg/m³)": round(m.predict(entrada)[0], 1)} for nombre, m in modelos.items()),
            hide_index=True,
            width="stretch",
        )
