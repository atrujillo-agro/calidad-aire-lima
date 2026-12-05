"""
Proyecto Final de Machine Learning — Calidad del Aire en Lima Metropolitana
============================================================================
Problema real: Lima es una de las ciudades con el aire más contaminado de
Latinoamérica. El PM2.5 (partículas finas) entra a los pulmones y a la sangre.
SENAMHI mide la calidad del aire y alerta a la población con el INCA.

1. Clasificación: predecir la categoría de calidad del aire del día
   (Buena / Moderada / Mala), según el INCA.
2. Regresión: predecir la concentración de PM2.5 (µg/m³).

Ambos modelos usan solo datos que se conocen antes de medir: la estación,
la fecha y el clima del día (temperatura, humedad y viento).

Pasos de este script:
    1. Cargar y limpiar los datos (datos/calidad_aire_lima.csv).
    2. Graficar el análisis exploratorio (EDA).
    3. Entrenar 3 modelos de clasificación y 3 de regresión.
    4. Evaluarlos con métricas y validación cruzada, y elegir el mejor.
    5. Guardar los modelos (.joblib), las métricas (.json) y los gráficos (.png).

Uso:  python entrenar.py
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # genera las imágenes sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
CARPETA = Path(__file__).resolve().parent
RUTA_DATOS = CARPETA / "datos" / "calidad_aire_lima.csv"
CARPETA_MODELOS = CARPETA / "modelos"
CARPETA_IMAGENES = CARPETA / "imagenes"

SEMILLA = 42  # para que los resultados sean siempre los mismos
ECA_PM25 = 50  # Estándar de Calidad Ambiental, 24 horas (D.S. N° 003-2017-MINAM)

OBJETIVO_CLASIFICACION = "Calidad del aire"
OBJETIVO_REGRESION = "PM2.5 (µg/m³)"
CATEGORIAS = ["Buena", "Moderada", "Mala"]
COLORES_CATEGORIAS = {"Buena": "#2ecc71", "Moderada": "#f1c40f", "Mala": "#e67e22"}  # colores del INCA
COLORES_ESTACIONES = {  # de la más contaminada a la más limpia
    "Ate (Pariachi)": "#e74c3c",
    "Jesús María (Campo de Marte)": "#3498db",
    "Villa María del Triunfo": "#2ecc71",
}

# Variables de entrada (las mismas para ambos modelos)
ENTRADAS = [
    "Estación",
    "Mes",
    "Día de la semana",
    "Temperatura (°C)",
    "Humedad relativa (%)",
    "Velocidad del viento (m/s)",
]
DIAS = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]

MODELOS_CLASIFICACION = {
    "Regresión Logística": LogisticRegression(max_iter=1000),
    "Árbol de Decisión": DecisionTreeClassifier(max_depth=6, random_state=SEMILLA),
    "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=SEMILLA),
}

MODELOS_REGRESION = {
    "Regresión Lineal": LinearRegression(),
    "Árbol de Decisión": DecisionTreeRegressor(max_depth=6, random_state=SEMILLA),
    "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=SEMILLA),
}

sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------------------
# 1. Datos
# ---------------------------------------------------------------------------
def agregar_variables_de_fecha(df):
    """De la fecha se obtiene el mes (estación del año) y el día de la semana (tráfico)."""
    fecha = pd.to_datetime(df["Fecha"])
    df["Mes"] = fecha.dt.month
    df["Día de la semana"] = fecha.dt.day_of_week.map(dict(enumerate(DIAS)))
    return df


def cargar_datos():
    """Lee el CSV y aplica la limpieza necesaria antes de entrenar."""
    df = pd.read_csv(RUTA_DATOS)

    # Días sin dato de PM2.5: sin el valor objetivo no se puede entrenar
    df = df.dropna(subset=[OBJETIVO_REGRESION])

    # Nota: los pocos valores nulos de humedad NO se eliminan; el Pipeline los rellena con la mediana
    return agregar_variables_de_fecha(df)


def crear_pipeline(estimador):
    """Preprocesamiento + modelo en un solo objeto (igual que en clase).

    - Columnas numéricas   -> rellenar nulos con la mediana + StandardScaler
    - Columnas categóricas -> OneHotEncoder (texto a columnas 0/1)
    """
    numericas = ["Mes", "Temperatura (°C)", "Humedad relativa (%)", "Velocidad del viento (m/s)"]
    categoricas = ["Estación", "Día de la semana"]

    preprocesamiento = ColumnTransformer([
        ("numericas", Pipeline([
            ("rellenar_nulos", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler()),
        ]), numericas),
        ("categoricas", OneHotEncoder(handle_unknown="ignore"), categoricas),
    ])
    return Pipeline([("preprocesamiento", preprocesamiento), ("modelo", estimador)])


# ---------------------------------------------------------------------------
# 2. Análisis exploratorio (EDA)
# ---------------------------------------------------------------------------
def graficar_eda(df):
    # a) Variables objetivo
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4.5))
    conteo = df[OBJETIVO_CLASIFICACION].value_counts().reindex(CATEGORIAS)
    ejes[0].bar(conteo.index, conteo.values, color=[COLORES_CATEGORIAS[c] for c in CATEGORIAS])
    ejes[0].set_title("Días según la calidad del aire (INCA)")
    ejes[0].set_ylabel("Registros (estación-día)")
    ejes[0].set_ylim(0, conteo.max() * 1.15)
    for i, valor in enumerate(conteo.values):
        ejes[0].text(i, valor + 20, str(valor), ha="center", fontweight="bold")

    sns.histplot(df[OBJETIVO_REGRESION], bins=40, kde=True, color="#3498db", ax=ejes[1])
    ejes[1].axvline(ECA_PM25, color="red", linestyle="--", label=f"ECA = {ECA_PM25} µg/m³")
    ejes[1].set_title("Distribución de la concentración de PM2.5")
    ejes[1].set_ylabel("Registros")
    ejes[1].legend()
    guardar_grafico("eda_variables_objetivo.png")

    # b) Diferencias entre estaciones
    plt.figure(figsize=(11, 4))
    sns.boxplot(data=df, y="Estación", x=OBJETIVO_REGRESION, hue="Estación",
                order=COLORES_ESTACIONES, palette=COLORES_ESTACIONES, legend=False)
    plt.axvline(ECA_PM25, color="red", linestyle="--", label=f"ECA = {ECA_PM25} µg/m³")
    plt.title("PM2.5 por estación de monitoreo")
    plt.legend()
    guardar_grafico("eda_estaciones.png")

    # c) Estacionalidad: el aire empeora en otoño-invierno
    mensual = df.groupby(["Mes", "Estación"])[OBJETIVO_REGRESION].mean().reset_index()
    plt.figure(figsize=(10, 4.5))
    sns.lineplot(data=mensual, x="Mes", y=OBJETIVO_REGRESION, hue="Estación", palette=COLORES_ESTACIONES, marker="o")
    plt.xticks(range(1, 13), ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Set", "Oct", "Nov", "Dic"])
    plt.title("PM2.5 promedio por mes y estación")
    guardar_grafico("eda_estacionalidad.png")

    # d) Correlaciones
    numericas = ["Mes", "Temperatura (°C)", "Humedad relativa (%)", "Velocidad del viento (m/s)", OBJETIVO_REGRESION]
    plt.figure(figsize=(7.5, 6))
    sns.heatmap(df[numericas].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlación entre variables numéricas")
    guardar_grafico("eda_correlacion.png")


# ---------------------------------------------------------------------------
# 3. Clasificación: ¿cómo estará la calidad del aire? (Buena / Moderada / Mala)
# ---------------------------------------------------------------------------
def entrenar_clasificacion(df):
    X = df[ENTRADAS]
    y = df[OBJETIVO_CLASIFICACION]

    # 80% entrenamiento / 20% prueba; stratify mantiene la proporción de cada clase
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEMILLA, stratify=y
    )
    validacion_cruzada = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)

    entrenados, filas, predicciones = {}, [], {}
    for nombre, estimador in MODELOS_CLASIFICACION.items():
        modelo = crear_pipeline(estimador)
        modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)

        # average="macro": cada clase pesa igual, aunque "Moderada" sea la mayoría
        filas.append({
            "Modelo": nombre,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precisión": precision_score(y_test, y_pred, average="macro"),
            "Recall": recall_score(y_test, y_pred, average="macro"),
            "F1": f1_score(y_test, y_pred, average="macro"),
            "F1 (validación cruzada)": cross_val_score(
                modelo, X, y, cv=validacion_cruzada, scoring="f1_macro"
            ).mean(),
        })
        entrenados[nombre] = modelo
        predicciones[nombre] = y_pred

    # El mejor es el de mayor F1 en validación cruzada (más confiable que una sola partición)
    tabla = pd.DataFrame(filas).round(4).sort_values("F1 (validación cruzada)", ascending=False)
    mejor = tabla.iloc[0]["Modelo"]

    graficar_matrices_confusion(y_test, predicciones)
    graficar_comparacion(tabla, ["Accuracy", "F1", "F1 (validación cruzada)"],
                         "Comparación de modelos de clasificación", "clasificacion_metricas.png")

    joblib.dump(entrenados, CARPETA_MODELOS / "clasificacion.joblib")
    return {"mejor_modelo": mejor, "metricas": tabla.to_dict(orient="records")}


# ---------------------------------------------------------------------------
# 4. Regresión: ¿cuánto PM2.5 habrá en el aire? (µg/m³)
# ---------------------------------------------------------------------------
def entrenar_regresion(df):
    X = df[ENTRADAS]
    y = df[OBJETIVO_REGRESION]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEMILLA
    )
    validacion_cruzada = KFold(n_splits=5, shuffle=True, random_state=SEMILLA)

    entrenados, filas, predicciones = {}, [], {}
    for nombre, estimador in MODELOS_REGRESION.items():
        modelo = crear_pipeline(estimador)
        modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)

        filas.append({
            "Modelo": nombre,
            "MAE (µg/m³)": mean_absolute_error(y_test, y_pred),
            "RMSE (µg/m³)": np.sqrt(mean_squared_error(y_test, y_pred)),
            "R²": r2_score(y_test, y_pred),
            "R² (validación cruzada)": cross_val_score(
                modelo, X, y, cv=validacion_cruzada, scoring="r2"
            ).mean(),
        })
        entrenados[nombre] = modelo
        predicciones[nombre] = y_pred

    tabla = pd.DataFrame(filas).round(4).sort_values("R² (validación cruzada)", ascending=False)
    mejor = tabla.iloc[0]["Modelo"]

    graficar_real_vs_predicho(y_test, predicciones)
    graficar_comparacion(tabla, ["R²", "R² (validación cruzada)"],
                         "Comparación de modelos de regresión", "regresion_metricas.png")

    joblib.dump(entrenados, CARPETA_MODELOS / "regresion.joblib")
    return {"mejor_modelo": mejor, "metricas": tabla.to_dict(orient="records")}


# ---------------------------------------------------------------------------
# Gráficos de evaluación
# ---------------------------------------------------------------------------
def graficar_matrices_confusion(y_test, predicciones):
    fig, ejes = plt.subplots(1, len(predicciones), figsize=(15, 4.5))
    for eje, (nombre, y_pred) in zip(ejes, predicciones.items()):
        matriz = confusion_matrix(y_test, y_pred, labels=CATEGORIAS)
        sns.heatmap(matriz, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=CATEGORIAS, yticklabels=CATEGORIAS, ax=eje)
        eje.set_title(nombre)
        eje.set_xlabel("Predicción")
        eje.set_ylabel("Valor real")
    guardar_grafico("clasificacion_matrices_confusion.png")


def graficar_real_vs_predicho(y_test, predicciones):
    fig, ejes = plt.subplots(1, len(predicciones), figsize=(15, 4.5))
    for eje, (nombre, y_pred) in zip(ejes, predicciones.items()):
        eje.scatter(y_test, y_pred, alpha=0.5, color="#2980b9", edgecolor="white")
        limites = [y_test.min(), y_test.max()]
        eje.plot(limites, limites, "r--", label="Predicción perfecta")
        eje.set_title(f"{nombre}  (R² = {r2_score(y_test, y_pred):.3f})")
        eje.set_xlabel("PM2.5 real (µg/m³)")
        eje.set_ylabel("PM2.5 predicho (µg/m³)")
        eje.legend()
    guardar_grafico("regresion_real_vs_predicho.png")


def graficar_comparacion(tabla, columnas, titulo, archivo):
    datos = tabla.melt(id_vars="Modelo", value_vars=columnas, var_name="Métrica", value_name="Valor")
    plt.figure(figsize=(9, 4.5))
    eje = sns.barplot(data=datos, x="Métrica", y="Valor", hue="Modelo")
    for barras in eje.containers:
        eje.bar_label(barras, fmt="%.3f", fontsize=8)
    plt.ylim(0, 1.1)
    plt.title(titulo)
    plt.legend(loc="lower right")
    guardar_grafico(archivo)


def guardar_grafico(archivo):
    plt.tight_layout()
    plt.savefig(CARPETA_IMAGENES / archivo, dpi=120)
    plt.close("all")


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def main():
    CARPETA_MODELOS.mkdir(exist_ok=True)
    CARPETA_IMAGENES.mkdir(exist_ok=True)

    print("1. Cargando y limpiando datos...")
    df = cargar_datos()
    print(f"   {len(df)} registros con medición, {df['Humedad relativa (%)'].isna().sum()} nulos de humedad (se imputan)")

    print("2. Generando gráficos de análisis exploratorio...")
    graficar_eda(df)

    print("3. Entrenando modelos de clasificación...")
    clasificacion = entrenar_clasificacion(df)

    print("4. Entrenando modelos de regresión...")
    regresion = entrenar_regresion(df)

    resumen = {"clasificacion": clasificacion, "regresion": regresion}
    with open(CARPETA_MODELOS / "metricas.json", "w", encoding="utf-8") as archivo:
        json.dump(resumen, archivo, indent=2, ensure_ascii=False)

    for tarea, resultado in resumen.items():
        print(f"\n=== {tarea.upper()} ===")
        print(pd.DataFrame(resultado["metricas"]).to_string(index=False))
        print(f"--> Mejor modelo: {resultado['mejor_modelo']}")

    # Verificación final: los modelos guardados se pueden cargar y usar
    dia = df[ENTRADAS].head(1)
    modelos = joblib.load(CARPETA_MODELOS / "clasificacion.joblib")
    print(f"\nPrueba con el primer registro: {modelos[clasificacion['mejor_modelo']].predict(dia)[0]}")
    print("Proceso completado.")


if __name__ == "__main__":
    main()
