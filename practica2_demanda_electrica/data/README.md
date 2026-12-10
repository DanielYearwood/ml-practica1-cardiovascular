# Datos

Ficheros de Red Eléctrica de España (REData) proporcionados en la asignatura. Sistema peninsular, del 1 de enero de 2021 al 31 de diciembre de 2023.

- `ree_horario.csv`: 26.280 filas, una por hora. Demanda real, prevista y programada (MW) y precios `precio_spot` y `pvpc` (€/MWh). La columna `fecha_hora` lleva el desfase respecto a UTC.
- `ree_generacion_diaria.csv`: 1.095 filas, una por día. Energía generada por tecnología y total (MWh).

Los datos se dejan tal como los da la API. La limpieza se hace en los notebooks.
