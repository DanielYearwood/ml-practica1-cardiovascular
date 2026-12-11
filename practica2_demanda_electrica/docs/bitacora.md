# Bitácora de la práctica 2

Registro de la evolución del planteamiento, las decisiones de diseño y los avances de la práctica.

## Organización del trabajo

| Fase | Contenido | Issue | Estado |
|------|-----------|-------|--------|
| 1 | Estructura y entorno | #21 | Completada |
| 2 | Análisis exploratorio de la demanda | #22 | Completada |
| 3 | Preprocesado de las series | #23 | Completada |
| 4 | Selección de variables | #24 | Pendiente |
| 5 | Modelos base | #25 | Completada |
| 6 | Modelos de árboles | #26 | Pendiente |
| 7 | Evaluación y ajuste de hiperparámetros | #27 | Pendiente |
| 8 | Comparación y conclusiones | #28 | Pendiente |
| 9 | Memoria, vídeo e informe de uso ético | #29 | Pendiente |

## Registro

### Inicio de la práctica 2

- Usamos el mismo repositorio que en la práctica 1, con el proyecto en otra carpeta.
- Entorno propio (`requirements.txt`, Python 3.11) con `skforecast` 0.18 y `lightgbm`, con las versiones del requirements de clase.
- Semilla, rutas, serie objetivo y horizonte en `src/config.py`.

### Fase 2: análisis exploratorio de la demanda (#22)

Notebook `notebooks/01_analisis_exploratorio.ipynb`. Las figuras y tablas están en `results/`.

- **Fechas.** La serie horaria está completa, sin horas repetidas ni perdidas. Los días de 23 y 25 horas son los cambios de hora.
- **Paso a diaria.** Usamos la media de cada día, porque la demanda es potencia media (MW). Hay 6 días a los que les faltan 17 horas (de 4:00 a 20:00) y los dejamos como hueco: 5 caen en el entrenamiento y 1 en el test.
- **Test.** Reservamos las últimas 14 semanas, como en el notebook III del Tema 3 (`N_TEST` en `src/config.py`). La estacionalidad semanal y la autocorrelación las analizamos solo con el entrenamiento.
- **Otros datos.** `pvpc` empieza el 01/06/2021, `gen_fuel_gas` está casi vacía y hay algunos valores negativos de generación.
- **Tendencia.** La media anual baja un 2,7 % en 2022 y un 2,5 % en 2023.
- **Estacionalidad anual.** Tiene picos en enero y julio y valles en primavera y otoño. Agosto queda por debajo de julio.
- **Estacionalidad semanal.** Es muy fuerte: el sábado baja un 10 % y el domingo un 16 % respecto a los laborables. La ACF es máxima en el retardo 7 (0,79), así que usamos m = 7.
- **Festivos y días atípicos.** Los festivos nacionales entre semana bajan la demanda alrededor de un 17 %, y también bajan la Navidad, la Semana Santa y los puentes. Los picos por arriba vienen del frío (Filomena) y de las olas de calor.
- **Estacionariedad.** El test ADF rechaza la raíz unitaria.
- **Para las siguientes fases.** Variables de calendario como exógenas y al menos 7 retardos de la demanda. Al imputar los huecos hay que tener cuidado con los domingos: interpolar entre el sábado y el lunes los sobreestima.

### Fase 3: preprocesado de las series (#23)

Notebook `notebooks/02_preprocesado.ipynb`. El código está en `src/preprocesado.py` y los siguientes notebooks lo usan con `preparar_datos()`.

- **Paso a diario.** Media de cada día en todas las columnas del fichero horario. Si a un día le falta alguna hora, queda como hueco.
- **Columnas descartadas.** `pvpc` (sin datos hasta el 01/06/2021, 151 días) y `gen_fuel_gas` (1.085 nulos de 1.095).
- **Generación negativa.** Son pocos valores y pequeños (`gen_carbón` y `gen_hidroeólica`). Los ponemos a 0.
- **Partición.** Primero dividimos (test con las últimas 14 semanas) y después imputamos, como en el notebook III.
- **Imputación.** Comparamos cuatro técnicas quitando 60 días conocidos del entrenamiento. La mejor es la media del mismo día de la semana anterior y la siguiente (MAE de unos 1.030 MW, frente a 1.190 de la lineal, que en los domingos sube a casi 3.000). En el test solo usamos la semana anterior, porque al predecir no se conoce el futuro.
- **Días para evaluar.** Los 6 días imputados de la demanda no se usan para evaluar (`dias_observados`).
- **Atípicos.** No los quitamos: festivos, Filomena y olas de calor son demanda real.

### Fase 5: modelos base (#25)

Notebook `notebooks/04_modelos_base.ipynb`. Las medidas de error y el backtesting están en `src/evaluacion.py`, para usarlos también con el resto de modelos.

- **Medidas.** ME, MAE, RMSE y MASE con m = 7, como en clase, calculadas solo con los días con demanda medida.
- **Validación cruzada.** Backtesting expansivo con `refit=True`, folds de 7 días y un año de entrenamiento inicial (91 folds).
- **Modelos.** Naïve, naïve estacional y `Ridge` con 7 y 14 retardos, con estrategia recursiva y directa.
- **Resultados.** El naïve estacional ya reduce mucho el error del naïve (MASE 1,05 frente a 1,63). El mejor modelo base es el `Ridge` directo con 14 retardos (MASE 0,93). Con 7 retardos no mejora al naïve estacional.
- **Error por paso.** Los `Ridge` son mucho mejores al día siguiente (MASE 0,58), pero en los días 6 y 7 ya no mejoran al naïve estacional. Los festivos son los días con más error, porque solo con retardos no se pueden anticipar.
