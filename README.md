# Pronóstico de la Calidad del Aire en Lima Metropolitana — Machine Learning

**Problema real:** Lima es una de las ciudades con el aire más contaminado de Latinoamérica. El **PM2.5**
(partículas finas de menos de 2.5 micras) entra a los pulmones y a la sangre, y causa enfermedades
respiratorias y cardiovasculares. Este proyecto pronostica la calidad del aire de un distrito a partir
del clima del día, para **alertar con anticipación** a la población sensible.

| Tarea | ¿Qué predice? | Modelos comparados | Modelo elegido |
| --- | --- | --- | --- |
| **Clasificación** | Categoría del INCA: *Buena*, *Moderada* o *Mala* | Regresión Logística, Árbol de Decisión, Random Forest | **Random Forest** (F1 validación cruzada = 0.815, Accuracy = 85%) |
| **Regresión** | Concentración de PM2.5 (µg/m³) | Regresión Lineal, Árbol de Decisión, Random Forest | **Random Forest** (R² validación cruzada = 0.874, MAE = 3.3 µg/m³) |

**Variables de entrada:** estación de monitoreo (distrito), fecha (→ mes y día de la semana), temperatura,
humedad relativa y velocidad del viento.

## Dataset

`datos/calidad_aire_lima.csv`: un registro diario durante 2025 para 3 estaciones de monitoreo de SENAMHI
(**3 × 365 = 1095 registros**): Ate (Pariachi), Jesús María (Campo de Marte) y Villa María del Triunfo,
que representan el peor, un caso intermedio y el mejor aire de Lima.

El dataset fue elaborado por el equipo a partir de información oficial:

| Información usada | Fuente |
| --- | --- |
| Promedio mensual de PM2.5 de cada estación | SENAMHI, publicado en el Informe Técnico *Estadísticas Ambientales* del INEI (2025-2026) |
| Categorías del INCA para PM2.5: Buena 0–12.5, Moderada 12.6–25, Mala 25.1–125 µg/m³ | R.M. N° 181-2016-MINAM |
| Estándar de Calidad Ambiental (ECA) de PM2.5: 50 µg/m³ en 24 horas | D.S. N° 003-2017-MINAM |
| Clima de Lima por mes; el PM2.5 baja con el viento y sube con la humedad | Boletines de SENAMHI |

El dataset incluye días sin dato de PM2.5 y de humedad,
que se tratan en la limpieza.

## Estructura

```text
proyecto-final-ml/
├── entrenar.py               # Limpieza, entrenamiento, métricas y gráficos (todo el ML)
├── app.py                    # Aplicación web (Streamlit): menú de páginas
├── utilidades.py             # Funciones compartidas por las páginas (cargar modelos, formulario, textos de los gráficos)
├── paginas/
│   ├── clasificacion.py      # Formulario: categoría de calidad del aire (INCA)
│   ├── regresion.py          # Formulario: concentración de PM2.5
│   └── metricas.py           # Métricas, gráficos y justificación de los modelos
├── notebooks/
│   └── Proyecto_Final_ML.ipynb   # Proceso explicado paso a paso
├── datos/
│   └── calidad_aire_lima.csv
├── modelos/                  # Modelos entrenados (.joblib) y métricas (.json)
├── imagenes/                 # Gráficos generados (.png)
└── requirements.txt
```

## Proceso

1. **Limpieza** (`cargar_datos`): se eliminan los días sin medición de PM2.5 y de la fecha se obtienen el
   *mes* y el *día de la semana*.
2. **Preprocesamiento** (`crear_pipeline`): `SimpleImputer` (rellena la humedad faltante con la mediana) +
   `StandardScaler` para columnas numéricas y `OneHotEncoder` para las de texto, dentro de un `Pipeline`.
3. **Entrenamiento:** 80% entrenamiento / 20% prueba.
4. **Evaluación:** métricas en prueba + validación cruzada de 5 particiones.
   - Clasificación: Accuracy, Precisión, Recall, F1 (macro, porque las categorías están desbalanceadas).
   - Regresión: MAE, RMSE, R².
5. **Selección:** se elige el modelo con el mejor resultado en validación cruzada.
6. **Despliegue:** aplicación web con Streamlit.

## Cómo ejecutarlo (Python 3.11 o superior)

**Windows** (PowerShell o CMD):

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

La aplicación se abre en <http://localhost:8501>. Para volver a entrenar los modelos y regenerar los
gráficos: `python entrenar.py`.

## Publicarlo en la web (Streamlit Community Cloud, gratis)

1. Subir esta carpeta a un repositorio de **GitHub** (sin la carpeta `.venv`).
2. Entrar a <https://share.streamlit.io> con la cuenta de GitHub.
3. **Create app** → elegir el repositorio, rama `main` y archivo `app.py`.
4. En *Advanced settings* elegir **Python 3.12** y pulsar **Deploy**.
