# Bitácora de la práctica 2

Registro de la evolución del planteamiento, las decisiones de diseño y los avances de la práctica.

## Organización del trabajo

| Fase | Contenido | Issue | Estado |
|------|-----------|-------|--------|
| 1 | Estructura y entorno | #21 | Completada |
| 2 | Análisis exploratorio de la demanda | #22 | Completada |
| 3 | Preprocesado de las series | #23 | Completada |
| 4 | Selección de variables | #24 | Completada |
| 5 | Modelos base | #25 | Completada |
| 6 | Modelos de árboles | #26 | Completada |
| 7 | Evaluación y ajuste de hiperparámetros | #27 | Completada |
| 8 | Comparación y conclusiones | #28 | Completada |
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

### Fase 4: selección de variables (#24)

Notebook `notebooks/03_seleccion_variables.ipynb`. Las variables de calendario están en `src/variables.py` (`variables_calendario()` y `LAGS`), para usarlas en todos los modelos.

- **Qué se conoce el día t.** Solo el calendario se conoce para los 7 días del horizonte, así que es lo único que entra como exógena. La demanda prevista y la programada son previsiones de REE que no llegan a 7 días. El precio y la generación solo se conocen hasta t.
- **Cómo comparamos.** Con el `Ridge` directo del notebook 04 y la misma validación cruzada, añadiendo los bloques de variables de uno en uno. Además del MASE, miramos el error en los días especiales, en la semana siguiente y en los días normales.
- **Calendario.** Día de la semana, festivos nacionales (puestos a mano), Semana Santa, puentes, Navidad, esos mismos días de hace una semana y el ciclo anual (senos y cosenos del día del año). Todos los bloques bajan el error. Los días especiales de hace 7 días son los que más ayudan, porque avisan de que el retardo de 7 días no fue un día normal.
- **Retardos.** Con el calendario, 7 retardos funcionan mejor que 14, 21 o 28. Las medias móviles no aportan con un modelo lineal (las volveremos a probar con los árboles).
- **Retardos de otras series.** Probados con `ForecasterDirectMultiVariate`. El precio y la generación no mejoran, y la demanda prevista mejora menos de un 1 %, así que las descartamos.
- **Resultado.** El MASE en validación cruzada baja de 0,93 a 0,70, y el modelo mejora al naïve estacional en los 7 pasos del horizonte. Los días especiales siguen siendo los de más error y el modelo predice algo de más (ME de unos −340 MW).

### Fase 5: modelos base (#25)

Notebook `notebooks/04_modelos_base.ipynb`. Las medidas de error y el backtesting están en `src/evaluacion.py`, para usarlos también con el resto de modelos.

- **Medidas.** ME, MAE, RMSE y MASE con m = 7, como en clase, calculadas solo con los días con demanda medida.
- **Validación cruzada.** Backtesting expansivo con `refit=True`, folds de 7 días y un año de entrenamiento inicial (91 folds).
- **Modelos.** Naïve, naïve estacional y `Ridge` con 7 y 14 retardos, con estrategia recursiva y directa.
- **Resultados.** El naïve estacional ya reduce mucho el error del naïve (MASE 1,05 frente a 1,63). El mejor modelo base es el `Ridge` directo con 14 retardos (MASE 0,93). Con 7 retardos no mejora al naïve estacional.
- **Error por paso.** Los `Ridge` son mucho mejores al día siguiente (MASE 0,58), pero en los días 6 y 7 ya no mejoran al naïve estacional. Los festivos son los días con más error, porque solo con retardos no se pueden anticipar.

### Fase 6: modelos de árboles (#26)

Notebook `notebooks/05_modelos_arboles.ipynb`.

- **Modelo.** LightGBM con los parámetros del notebook I del tema 3 (`min_child_samples=5`) y `n_jobs=1`, que con tan pocos datos hace el backtesting varias veces más rápido. En Mac hay que instalar `libomp` (`brew install libomp`) para que funcione LightGBM.
- **Cómo comparamos.** Con las variables del notebook 03 (7 retardos y calendario), la misma validación cruzada y el `Ridge` directo como referencia.
- **Recursiva frente a directa.** Con LightGBM la recursiva es mejor (MASE 0,71 frente a 0,78), en todos los pasos del horizonte, sin sesgo y bastante más rápida. Al revés que con el `Ridge`, donde la directa era algo mejor.
- **Variables.** Más retardos, medias móviles y diferenciar la serie empeoran el resultado, así que nos quedamos con las mismas variables.
- **Frente al `Ridge`.** El `Ridge` directo sigue siendo algo mejor en conjunto (0,70) y en todos los pasos, sobre todo en los días especiales. Pero predice de más, cada vez más con el horizonte (unos −490 MW a 7 días), posiblemente por la bajada de la demanda. LightGBM recursivo casi no tiene sesgo y desde la segunda mitad de 2022 se equivoca menos que el `Ridge`.
- **Para la evaluación.** Llevamos los dos candidatos al test: el `Ridge` directo y LightGBM recursivo, con 7 retardos y el calendario.

### Fase 7: ajuste de hiperparámetros y evaluación en test (#27)

Notebook `notebooks/06_evaluacion.ipynb`.

- **Ajuste.** Con la misma validación cruzada. Naïve estacional con 1 a 4 semanas, `Ridge` directo con búsqueda en rejilla (`alpha` y retardos) y LightGBM recursivo con búsqueda aleatoria de 30 combinaciones para 7 y 14 retardos.
- **Resultados del ajuste.** El naïve estacional es mejor con una semana. En el `Ridge` la regularización casi no influye hasta `alpha` = 10 y 7 retardos siguen siendo los mejores. LightGBM mejora algo (MASE de 0,71 a 0,70) con 800 árboles de 7 hojas y `reg_lambda` = 10.
- **Elección.** Los dos candidatos empatan en validación cruzada (0,696 y 0,697). Elegimos el `Ridge` directo, que es más sencillo y se equivoca menos en los días especiales.
- **Test.** Se usa una sola vez: cada modelo se entrena con todo el entrenamiento (`refit=False`) y el origen avanza un día (92 orígenes, horizontes completos). MASE de 0,45 para el `Ridge`, 0,53 para LightGBM y 0,97 para el naïve estacional. A un día los dos modelos son iguales, pero LightGBM empeora más con el horizonte.
- **Validación cruzada frente a test.** Los tres modelos tienen menos error en el test, también el naïve estacional, así que el otoño de 2023 parece un periodo más fácil. El orden de los modelos se mantiene.
- **Modelo final.** El `Ridge` reentrenado con todos los datos predice la primera semana de 2024. Las predicciones del test quedan en `results/evaluacion_test_predicciones.csv` para la comparación.

### Fase 8: comparación de modelos y conclusiones (#28)

Notebook `notebooks/07_comparacion.ipynb`. Sigue la estructura de la comparación de la práctica 1.

- **Rendimiento.** Tabla con los modelos de cada notebook en la validación cruzada: del naïve (MASE 1,63) al `Ridge` directo con calendario (0,70). El salto grande lo da el calendario, no el cambio de modelo. En el test, el `Ridge` se equivoca menos que LightGBM en 10 de las 14 semanas, y la semana más difícil es la de Navidad.
- **Complejidad.** El `Ridge` directo tiene 189 coeficientes y LightGBM 800 árboles con 5.600 hojas. LightGBM tarda bastante más en entrenarse y en la validación cruzada, y tiene muchos más hiperparámetros.
- **Interpretabilidad.** Los coeficientes del `Ridge` se pueden pasar a MW: un festivo baja la predicción unos 2.800-3.700 MW, y cada modelo se apoya en el último día conocido y en el mismo día de la semana anterior. De LightGBM solo tenemos la importancia de las variables.
- **Robustez.** Los dos cambian mucho de una semana a otra. En la primera mitad de 2022 el `Ridge` es mucho mejor, y desde julio de 2022 lo es LightGBM, que mejora con más datos. El `Ridge` casi no depende de los hiperparámetros y siempre predice algo de más.
- **Tests estadísticos.** Test de Diebold-Mariano (con la corrección de Harvey, Leybourne y Newbold y la de Holm). Los dos modelos son significativamente mejores que el naïve estacional, pero entre ellos no hay diferencia significativa ni en la validación cruzada (p = 0,94) ni en el test (p = 0,11).
- **Conclusión.** Nos quedamos con el `Ridge` directo: empata en la validación cruzada, es mejor en el test, es más sencillo y se puede explicar. No es una elección clara, y con más datos habría que volver a compararlo con LightGBM.
- **Limitaciones.** Sin temperatura, festivos solo nacionales, la variable `navidad` igual para todo el periodo, un test corto y fácil, pocos datos y el sesgo del `Ridge` por la bajada de la demanda.
