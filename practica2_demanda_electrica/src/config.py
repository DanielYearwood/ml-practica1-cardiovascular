"""Configuración común de la práctica 2."""

from pathlib import Path

# Semilla para garantizar la reproducibilidad
SEED = 42

# Rutas
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
HORARIO_FILE = DATA_DIR / "ree_horario.csv"
DIARIO_FILE = DATA_DIR / "ree_generacion_diaria.csv"

# Serie a predecir y horizonte (días)
TARGET = "demanda_real"
STEPS = 7

# Estacionalidad semanal, para el naïve estacional y el MASE
PERIODO = 7

# Tamaño del test (días): las últimas 14 semanas, como en el notebook III del Tema 3
N_TEST = 14 * 7
