# Machine Learning — Práctica 2: Predicción de la demanda eléctrica

Máster Universitario en Inteligencia Artificial, Universidad de Murcia. Curso 2026/2027.

## Autores

- Daniel Alexander Yearwood Agames — dalexander.yearwood@um.es
- Mario Castillo Gutiérrez — mario.c@um.es

## Descripción del problema

Red Eléctrica de España publica la demanda de energía, los precios del mercado y la generación por tecnología. Con los datos de 2021 a 2023 del sistema peninsular, se busca predecir la demanda eléctrica diaria de los próximos 7 días (`demanda_real`, de t+1 a t+7) a partir de la información disponible hasta el día t.

Al predecir solo se puede usar la información que existe en ese momento.

## Objetivos

1. Análisis exploratorio de la serie objetivo.
2. Preprocesado: revisar la calidad de los datos y prepararlos para el modelado.
3. Selección de variables y de sus transformaciones, justificada según el objetivo y el horizonte.
4. Entrenamiento de al menos tres modelos distintos con `skforecast`.
5. Evaluación con al menos tres métricas y ajuste de hiperparámetros.
6. Conclusiones sobre el mejor modelo (rendimiento, complejidad, interpretabilidad y robustez).
7. Opcional: análisis estadístico.

## Estructura

```
practica2_demanda_electrica/
├── data/              # Datos de REE (ree_horario.csv y ree_generacion_diaria.csv)
├── docs/
│   └── bitacora.md    # Evolución del proyecto y decisiones de diseño
├── notebooks/
│   ├── 01_analisis_exploratorio.ipynb
│   ├── 02_preprocesado.ipynb
│   ├── 03_seleccion_variables.ipynb
│   ├── 04_modelos_base.ipynb
│   ├── 05_modelos_arboles.ipynb
│   ├── 06_evaluacion.ipynb
│   └── 07_comparacion.ipynb
├── results/           # Figuras y tablas generadas
├── src/
│   ├── config.py        # Rutas, semilla y parámetros comunes
│   ├── preprocesado.py  # Paso a diario, limpieza, partición e imputación
│   ├── variables.py     # Variables de calendario (festivos, días especiales, ciclo anual)
│   └── evaluacion.py    # Medidas de error y backtesting
├── requirements.txt
└── README.md
```

## Reproducción

Requisito: Python 3.11.

```bash
cd practica2_demanda_electrica

# Crear y activar el entorno virtual
python3.11 -m venv env
source env/bin/activate        # Windows: env\Scripts\activate

# Instalar dependencias
pip install -r requirements.txt

# Abrir los notebooks
jupyter lab
```

Los datos se incluyen en la carpeta `data/`.

En macOS, LightGBM necesita la librería OpenMP: `brew install libomp`.

Todos los procesos aleatorios usan la semilla definida en `src/config.py` (`SEED = 42`).

## Entregables

- Repositorio GitHub (este repositorio, carpeta `practica2_demanda_electrica/`).
- Memoria técnica (plantilla IEEE, máximo 15 páginas).
- Vídeo explicativo (máximo 7 minutos).
- Informe de uso ético y responsable.
