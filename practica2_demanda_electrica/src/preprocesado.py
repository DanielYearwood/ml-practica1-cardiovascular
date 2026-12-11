"""Carga y preprocesado de los datos de REE.

1. La serie horaria pasa a diaria con la media de cada día (potencia media, MW).
   Los días con horas sin dato quedan como hueco.
2. La generación diaria se limpia: fuera `gen_fuel_gas` y los negativos pasan a 0.
3. Partición cronológica en entrenamiento y test (últimas N_TEST filas).
4. Los huecos se rellenan después de la partición, con el mismo día de la
   semana de alrededor: en entrenamiento la media de la semana anterior y la
   siguiente, y en test solo la semana anterior (no se puede mirar el futuro).

Uso típico en los notebooks:

    from src.preprocesado import preparar_datos
    train, test, dias_observados = preparar_datos()
"""

import pandas as pd

from src.config import HORARIO_FILE, DIARIO_FILE, TARGET, PERIODO, N_TEST

# pvpc no tiene datos hasta junio de 2021 y gen_fuel_gas está casi vacía
COLUMNAS_DESCARTADAS = ["pvpc", "gen_fuel_gas"]


def cargar_horario():
    """Lee ree_horario.csv con el índice en hora peninsular."""
    horario = pd.read_csv(HORARIO_FILE)
    # primero a UTC (sin horas repetidas) y luego a la hora de Madrid
    horario.index = pd.to_datetime(horario["fecha_hora"], utc=True).dt.tz_convert("Europe/Madrid")
    horario.index.name = "fecha_hora"
    return horario.drop(columns="fecha_hora")


def a_diario(horario):
    """Media diaria de cada columna. Si al día le faltan horas, queda NaN."""
    media = horario.resample("D").mean()
    horas = horario.resample("D").size()       # 23, 24 o 25 con el cambio de hora
    con_dato = horario.resample("D").count()
    media = media.mask(con_dato.lt(horas, axis=0))
    media.index = media.index.tz_localize(None)
    media.index.name = "fecha"
    return media.asfreq("D")


def cargar_generacion():
    """Lee ree_generacion_diaria.csv y pone a 0 los valores negativos."""
    diario = pd.read_csv(DIARIO_FILE, parse_dates=["fecha"]).set_index("fecha")
    return diario.clip(lower=0).asfreq("D")


def cargar_diario():
    """Demanda, precios y generación en una tabla diaria (con huecos)."""
    datos = a_diario(cargar_horario()).join(cargar_generacion())
    return datos.drop(columns=COLUMNAS_DESCARTADAS)


def dividir_train_test(datos, n_test=N_TEST):
    """Partición cronológica: las últimas n_test filas son el test."""
    return datos.iloc[:-n_test].copy(), datos.iloc[-n_test:].copy()


def imputar_estacional(serie, solo_pasado=False, m=PERIODO):
    """Rellena cada hueco con el mismo día de la semana anterior y posterior.

    Con solo_pasado=True usa solo la semana anterior (naïve estacional), que
    es lo único que se conocería al predecir. Si no hay vecino, interpolación lineal.
    """
    anterior = serie.shift(m)
    if solo_pasado:
        relleno = anterior
    else:
        relleno = pd.concat([anterior, serie.shift(-m)], axis=1).mean(axis=1)
    serie = serie.fillna(relleno)
    if solo_pasado:
        return serie.ffill()
    return serie.interpolate(method="linear", limit_direction="both")


def imputar(train, test, m=PERIODO):
    """Imputa entrenamiento y test por separado, sin fuga de información."""
    train_imp = train.apply(imputar_estacional, m=m)
    # en test solo hay pasado: se pega el final del entrenamiento para tener la semana anterior
    junto = pd.concat([train_imp.tail(m), test])
    test_imp = junto.apply(imputar_estacional, solo_pasado=True, m=m).iloc[m:]
    return train_imp, test_imp


def preparar_datos(n_test=N_TEST):
    """Datos diarios imputados y días con demanda real medida (para evaluar)."""
    datos = cargar_diario()
    dias_observados = datos.index[datos[TARGET].notna()]
    train, test = dividir_train_test(datos, n_test)
    train, test = imputar(train, test)
    return train, test, dias_observados
