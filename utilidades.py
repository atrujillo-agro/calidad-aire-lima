"""Funciones compartidas por las páginas de la aplicación web."""

import datetime
import json

import joblib
import pandas as pd
import streamlit as st

from entrenar import CARPETA_MODELOS, ENTRADAS, agregar_variables_de_fecha, cargar_datos

# Mensajes oficiales del INCA para la población (R.M. N° 181-2016-MINAM)
RECOMENDACIONES = {
    "Buena": "La calidad del aire es satisfactoria y no representa un riesgo para la salud. "
             "Puede realizar actividades al aire libre.",
    "Moderada": "La población sensible (niños, adultos mayores, gestantes, personas con enfermedades "
                "respiratorias o cardiovasculares) podría experimentar algunos problemas de salud. "
                "Puede realizar actividades al aire libre con ciertas restricciones para la población sensible.",
    "Mala": "La población sensible podría experimentar problemas de salud y la población en general "
            "podría sentirse afectada. Evitar realizar ejercicio y actividades al aire libre.",
}

# Qué se ve en cada gráfico
GRAFICOS = {
    "eda_variables_objetivo": "Como se puede ver, la barra más alta es **Moderada** (514 días, casi la mitad). "
        "En la derecha, la mayoría de días tiene poco PM2.5 (el pico está cerca de 15), pero algunos pasan "
        "la línea roja, que es el límite permitido (50).",
    "eda_estaciones": "**Ate** tiene la caja más a la derecha: es el distrito más contaminado (promedio 35.5) "
        "y el único que pasa el límite de 50. **Villa María del Triunfo** es el más limpio (promedio 12.3).",
    "eda_estacionalidad": "El punto más alto es **Ate en setiembre** (55.7) y el más bajo **Villa María del "
        "Triunfo en octubre** (7.0). En Ate la contaminación sube mucho en invierno.",
    "eda_correlacion": "Mientras más cerca de 1 o -1, más relacionadas están dos variables. Con el PM2.5 la más "
        "fuerte es el **viento** (-0.34): cuando hay más viento, hay menos contaminación.",
    "clasificacion_metricas": "La barra más alta en las tres medidas es la de **Random Forest**: acierta el "
        "85% de los días. Por eso lo elegimos.",
    "clasificacion_matrices_confusion": "La diagonal son los aciertos. **Random Forest** acierta 178 de 209 días. "
        "Cuando falla, confunde con la categoría vecina: nunca confunde Buena con Mala.",
    "regresion_metricas": "R² indica qué tan bien predice el modelo (1 es perfecto). **Random Forest** tiene la "
        "barra más alta (0.87) y **Regresión Lineal** la más baja (0.68).",
    "regresion_real_vs_predicho": "Mientras más pegados los puntos a la línea roja, mejor. En **Random Forest** "
        "están más juntos. La **Regresión Lineal** se aleja más, sobre todo en los valores altos.",
}


@st.cache_resource
def cargar_modelos(tarea):
    """Carga el diccionario {nombre: modelo} de 'clasificacion' o 'regresion'."""
    return joblib.load(CARPETA_MODELOS / f"{tarea}.joblib")


@st.cache_data
def cargar_metricas():
    with open(CARPETA_MODELOS / "metricas.json", encoding="utf-8") as archivo:
        return json.load(archivo)


@st.cache_data
def datos_de_referencia():
    """Dataset limpio: se usa para llenar las opciones del formulario."""
    return cargar_datos()


def formulario_condiciones(df):
    """Campos de entrada (iguales para ambos modelos). Devuelve una fila lista para predecir."""
    col1, col2 = st.columns(2)
    with col1:
        estacion = st.selectbox("Estación de monitoreo (distrito)", sorted(df["Estación"].unique()))
        fecha = st.date_input("Fecha", value=datetime.date(2025, 7, 15), format="DD/MM/YYYY")
        temperatura = st.number_input("Temperatura promedio (°C)", min_value=10.0, max_value=35.0, value=17.5, step=0.5)
    with col2:
        humedad = st.slider("Humedad relativa (%)", min_value=50, max_value=100, value=88)
        viento = st.number_input("Velocidad del viento (m/s)", min_value=0.0, max_value=8.0, value=2.0, step=0.1)

    fila = pd.DataFrame([{
        "Fecha": fecha,
        "Estación": estacion,
        "Temperatura (°C)": temperatura,
        "Humedad relativa (%)": humedad,
        "Velocidad del viento (m/s)": viento,
    }])
    # Mismo paso de limpieza que en el entrenamiento: fecha -> mes y día de la semana
    return agregar_variables_de_fecha(fila)[ENTRADAS]
