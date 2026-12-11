"""Medidas de error y backtesting, como en los notebooks II y III del tema 3.

Las medidas se calculan solo con los días con demanda medida (dias_observados):
los días imputados no son reales y no sirven para evaluar.
"""

from copy import deepcopy

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from skforecast.model_selection import TimeSeriesFold, backtesting_forecaster

from src.config import STEPS, PERIODO

# un año de entrenamiento inicial, para que el modelo vea todas las estaciones
INITIAL_TRAIN_SIZE = 365


def medidas_error(y_true, y_pred, y_train, m=PERIODO):
    """ME, MAE, RMSE y MASE (con denominador estacional de periodo m)."""
    e = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    escala = np.mean(np.abs(y_train.values[m:] - y_train.values[:-m]))
    return {"ME": e.mean(),
            "MAE": np.abs(e).mean(),
            "RMSE": np.sqrt((e ** 2).mean()),
            "MASE": np.abs(e).mean() / escala}


def medidas_observadas(predicciones, y, y_train, dias_observados):
    """Medidas de error usando solo los días con dato real."""
    p = predicciones[predicciones.index.isin(dias_observados)]
    return medidas_error(y.loc[p.index], p["pred"], y_train)


def particion_cv(fold_stride=None, refit=True, initial_train_size=INITIAL_TRAIN_SIZE,
                 window_size=None):
    """Validación cruzada expansiva con particiones de test del tamaño del horizonte."""
    return TimeSeriesFold(steps=STEPS,
                          initial_train_size=initial_train_size,
                          window_size=window_size,
                          fold_stride=fold_stride,
                          refit=refit,
                          fixed_train_size=False,
                          gap=0,
                          allow_incomplete_fold=fold_stride is None,
                          verbose=False)


def backtesting_modelo(forecaster, y, cv, exog=None, **kwargs):
    """Backtesting de un predictor univariante, ajustando la diferenciación de cv a la del predictor."""
    cv = deepcopy(cv)
    cv.set_params({"differentiation": getattr(forecaster, "differentiation_max", None)})
    _, predicciones = backtesting_forecaster(forecaster=forecaster, y=y, exog=exog, cv=cv,
                                             metric="mean_absolute_error", n_jobs="auto",
                                             verbose=False, show_progress=False, **kwargs)
    return predicciones


def particion_test(n_train, window_size=None):
    """Test una sola vez: el modelo se entrena con todo el entrenamiento y el origen
    de predicción avanza un día cada vez (solo horizontes completos)."""
    return TimeSeriesFold(steps=STEPS,
                          initial_train_size=n_train,
                          window_size=window_size,
                          fold_stride=1,
                          refit=False,
                          fixed_train_size=False,
                          gap=0,
                          allow_incomplete_fold=False,
                          verbose=False)


def errores_por_paso(predicciones, y, dias_observados, metrica=mean_absolute_error):
    """Error de cada paso del horizonte (solo con los días con dato real)."""
    df = predicciones.copy()
    df["paso"] = df.groupby("fold").cumcount() + 1   # posición dentro de cada fold
    df = df[df.index.isin(dias_observados)]
    df["real"] = y.loc[df.index].values
    errores = pd.Series({paso: metrica(g["real"], g["pred"]) for paso, g in df.groupby("paso")})
    errores.index.name = "Paso del horizonte"
    return errores
