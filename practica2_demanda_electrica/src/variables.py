"""Variables de calendario para los modelos.

Se conocen de antemano para los 7 días del horizonte, así que pueden entrar
como exógenas. El resto de columnas de REE solo se conocen hasta el día t y
solo podrían entrar por sus retardos (ver notebook 03).

Uso típico en los notebooks:

    from src.variables import variables_calendario, LAGS
    exog_train = variables_calendario(train.index)
"""

import numpy as np
import pandas as pd

# retardos de la demanda elegidos en el notebook 03
LAGS = 7

# festivos nacionales de fecha fija (no está la librería holidays en el requirements de clase)
FESTIVOS_FIJOS = {"01-01": "Año Nuevo", "01-06": "Reyes", "05-01": "Día del Trabajo",
                  "08-15": "Asunción", "10-12": "Fiesta Nacional", "11-01": "Todos los Santos",
                  "12-06": "Constitución", "12-08": "Inmaculada", "12-25": "Navidad"}

# domingo de Resurrección de cada año
PASCUA = {2020: "2020-04-12", 2021: "2021-04-04", 2022: "2022-04-17",
          2023: "2023-04-09", 2024: "2024-03-31"}

DIAS = ["lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo"]
ESPECIALES = ["festivo", "semana_santa", "puente", "navidad"]

# columnas de cada bloque, para poder probarlos por separado
BLOQUES = {
    "dia_semana": [f"dia_{d}" for d in DIAS],
    "especiales": ESPECIALES,
    "hace_7": [f"{c}_hace_7" for c in ESPECIALES],
    "ciclo_anual": ["anual_sin1", "anual_cos1", "anual_sin2", "anual_cos2"],
}


def festivos_nacionales(anios):
    """Festivos nacionales (fecha fija y Viernes Santo) de los años indicados."""
    festivos = {}
    for anio in anios:
        for dia, nombre in FESTIVOS_FIJOS.items():
            festivos[pd.Timestamp(f"{anio}-{dia}")] = nombre
        # el Viernes Santo es dos días antes del domingo de Pascua
        festivos[pd.Timestamp(PASCUA[anio]) - pd.Timedelta("2D")] = "Viernes Santo"
    return pd.Series(festivos).sort_index()


def dias_especiales(indice):
    """Festivos, Semana Santa, puentes y Navidad (0 o 1) para cada día del índice."""
    anios = range(indice.min().year, indice.max().year + 1)
    festivos = festivos_nacionales(anios).index
    especiales = pd.DataFrame(0, index=indice, columns=ESPECIALES)

    especiales["festivo"] = indice.isin(festivos).astype(int)

    # jueves santo y lunes de pascua: festivos en muchas comunidades
    for anio in anios:
        pascua = pd.Timestamp(PASCUA[anio])
        dias = [pascua - pd.Timedelta("3D"), pascua + pd.Timedelta("1D")]
        especiales.loc[especiales.index.isin(dias), "semana_santa"] = 1

    # puente: el lunes antes de un festivo en martes, el viernes después de un
    # festivo en jueves, o un laborable entre dos festivos
    puentes = []
    for f in festivos:
        dia_antes = f - pd.Timedelta("1D")
        dia_despues = f + pd.Timedelta("1D")
        if f.dayofweek == 1:                       # martes
            puentes.append(dia_antes)
        if f.dayofweek == 3:                       # jueves
            puentes.append(dia_despues)
        if f + pd.Timedelta("2D") in festivos and dia_despues.dayofweek < 5:
            puentes.append(dia_despues)
    puentes = [p for p in puentes if p not in festivos]   # un festivo no cuenta como puente
    especiales["puente"] = indice.isin(puentes).astype(int)

    # del 24 de diciembre al 6 de enero
    especiales["navidad"] = (((indice.month == 12) & (indice.day >= 24))
                             | ((indice.month == 1) & (indice.day <= 6))).astype(int)
    return especiales


def variables_calendario(indice):
    """Variables exógenas de calendario para un índice diario.

    - dia_*: día de la semana (una columna por día).
    - festivo, semana_santa, puente, navidad: días especiales.
    - *_hace_7: si el mismo día de la semana anterior fue especial. Avisan al
      modelo de que el retardo de 7 días no es un día normal.
    - anual_*: ciclo anual con senos y cosenos del día del año (dos ondas,
      porque la demanda tiene dos picos al año).
    """
    indice = pd.DatetimeIndex(indice)
    # 7 días más por delante para poder calcular las columnas _hace_7
    extendido = pd.date_range(indice.min() - pd.Timedelta("7D"), indice.max(), freq="D")
    especiales = dias_especiales(extendido)
    hace_7 = especiales.shift(7).add_suffix("_hace_7")

    # una columna por día de la semana (dayofweek: 0 es lunes y 6 domingo)
    dias = pd.DataFrame(index=extendido)
    for numero, nombre in enumerate(DIAS):
        dias[f"dia_{nombre}"] = (extendido.dayofweek == numero).astype(int)

    angulo = 2 * np.pi * extendido.dayofyear / 365.25
    ciclo = pd.DataFrame({"anual_sin1": np.sin(angulo), "anual_cos1": np.cos(angulo),
                          "anual_sin2": np.sin(2 * angulo), "anual_cos2": np.cos(2 * angulo)},
                         index=extendido)

    calendario = pd.concat([dias, especiales, hace_7, ciclo], axis=1).loc[indice]
    calendario.index.name = indice.name
    return calendario.astype(float)
