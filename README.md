# Sport Performance Analytics: Arquitecturas de Inteligencia Predictiva Aplicada a la Predicción de Partidos

Repositorio oficial del Trabajo Fin de Máster (Máster Universitario en Inteligencia Artificial) en la Universidad Tecnológica Atlántico-Mediterráneo (UTAMED).

Este proyecto desarrolla una plataforma de analítica de datos orientada al fútbol profesional (LaLiga española). El sistema integra técnicas de Ciencia de Datos para la extracción y preparación de variables (Feature Engineering), algoritmos predictivos para la clasificación de resultados (1X2) y el despliegue de una herramienta visual e interactiva que incorpora simulaciones de Monte Carlo, explicabilidad algorítmica (SHAP) y la integración de una API de IA generativa (Google Gemini) en la aplicación web para consultas en lenguaje natural mediante Contexto Inyectado.

**Autor:** Carlos Iniesta Serrano

---

## Estructura del Repositorio

El proyecto está organizado de la siguiente manera para garantizar su correcta ejecución y modularidad:

* `data/`: Directorio destinado a almacenar los conjuntos de datos originales y procesados. *(Nota: Por políticas de peso, los archivos CSV no se suben al repositorio. Ver sección de Datos).*
* `notebooks/`: Cuadernos de Jupyter con el desarrollo paso a paso.
    * `01_data_extraction_and_cleaning.ipynb`: Extracción y limpieza inicial.
    * `02_feature_engineering_and_eda.ipynb`: Análisis Exploratorio de Datos (EDA) y creación de variables dinámicas (promedios móviles, rachas).
    * `03_model_training_and_evaluation.ipynb`: Entrenamiento de modelos (Regresión Logística, Random Forest, XGBoost), validación temporal cruzada (TimeSeriesSplit) y exportación de modelos.
* `models/`: Carpeta donde se guardan los modelos entrenados (`.pkl` o `.joblib`) exportados desde los cuadernos.
* `app.py`: Archivo principal de la interfaz web desarrollada en Streamlit.
* `requirements.txt`: Archivo con las dependencias y versiones exactas necesarias para reproducir el entorno.

---

## Origen de los Datos (Dataset)

Para poder ejecutar los cuadernos y la aplicación web, es necesario descargar los datos históricos de LaLiga (temporadas 2020/2021 hasta 2025/2026). 

1.  Dirígete al portal [Football-Data.co.uk](https://www.football-data.co.uk/spainm.php).
2.  Descarga los archivos CSV correspondientes a la Primera División de España (SP1) de las temporadas indicadas.
3.  Guarda los archivos descargados dentro de la carpeta `data/` en la raíz de este proyecto.

---

## Instalación y Configuración del Entorno

Para garantizar la reproducibilidad del proyecto en un entorno local, se recomienda utilizar Python 3.10 y crear un entorno virtual aislado.

**1. Clonar el repositorio:**
`git clone https://github.com/carlosiniestas02/TFM-LaLiga-Analytics.git`
`cd TFM-LaLiga-Analytics`

**2. Crear y activar el entorno virtual:**

* **Windows:**
    `python -m venv venv`
    `venv\Scripts\activate`

* **Mac/Linux:**
    `python3 -m venv venv`
    `source venv/bin/activate`

**3. Instalar dependencias:**
Las versiones exactas para garantizar la estabilidad están en el archivo de requerimientos:
`pip install -r requirements.txt`

*(Dependencias principales: `pandas==2.2.0`, `scikit-learn==1.4.0`, `xgboost==2.0.3`, `streamlit==1.31.0`, `shap==0.44.1`, `google-generativeai==0.3.2`).*

**4. Configuración de Variables de Entorno (API de IA):**
Para el correcto funcionamiento del módulo de Asistente Inteligente (Tabular RAG), el proyecto requiere la integración de la API de Google Gemini. 
Crea un archivo `.env` en la raíz del proyecto (o configura tus variables de entorno locales) y añade tu clave proporcionada por Google AI Studio:

`GEMINI_API_KEY="tu_clave_api_aqui"`

---

## Ejecución de la Aplicación (Streamlit)

Una vez completados los pasos anteriores y generados los modelos predictivos mediante los Jupyter Notebooks, puedes desplegar la aplicación web ejecutando el siguiente comando en la terminal:

`streamlit run app.py`

Esto compilará el código y abrirá automáticamente una nueva pestaña en tu navegador web predeterminado (por defecto en `http://localhost:8501`), mostrando el dashboard interactivo de Sport Performance Analytics.
