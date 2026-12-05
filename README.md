# Calidad del aire en Lima

La app predice la concentración de PM2.5 y la categoría de calidad del aire (INCA) según la estación, la fecha y el clima.

Para preparar el CSV se tomaron como referencia los valores mensuales de PM2.5 calculados a partir de registros del SENAMHI que publica el INEI. [Boletines de Estadísticas Ambientales](https://www.inei.gob.pe/biblioteca-virtual/boletines/estadisticas-ambientales/)

## Requisitos del proyecto

- Se comparan **tres modelos de clasificación y tres de regresión**. La página **Métricas y justificación** explica por qué se eligió Random Forest en ambas tareas.
- El ZIP reúne el código, el notebook, el dataset y las dependencias para la Tarea N.° 10. El informe PDF está preparado para la Práctica N.° 04.
- **La publicación de la app en la web está pendiente.**

## Cómo ejecutarlo en Windows

Con Python 3.12 instalado, abre PowerShell en la carpeta que contiene `app.py` y ejecuta estos comandos.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Abre <http://localhost:8501>.
