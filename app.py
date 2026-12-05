"""
Aplicación web del proyecto (Streamlit).
Ejecutar con:  streamlit run app.py
"""

import streamlit as st

st.set_page_config(page_title="Calidad del Aire en Lima | Machine Learning", page_icon="🌫️", layout="wide")

pagina = st.navigation([
    st.Page("paginas/clasificacion.py", title="Calidad del aire (INCA)", icon="🚦"),
    st.Page("paginas/regresion.py", title="Concentración de PM2.5", icon="🌫️"),
    st.Page("paginas/metricas.py", title="Métricas y justificación", icon="📊"),
])

st.sidebar.caption(
    "Proyecto Final de Machine Learning — Pronóstico de la calidad del aire en Lima Metropolitana "
    "a partir del clima y la estación de monitoreo."
)

pagina.run()
