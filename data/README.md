# Datos de entrada

- `mapas.geojson`: capa de amenaza por incendio forestal (densidad de incendios por km² en cinco temporadas, CONAF/SENAPRED). De aquí se derivan los sectores de monitoreo.
- `riesgo_historico_conaf.csv`: ocurrencia y superficie afectada por comuna, preprocesada desde el registro histórico de CONAF «Resumen de Ocurrencia y Daño por Comuna, 1985 - 2024_octubre».
- `igniciones.csv` (opcional): registro de igniciones, una fila por incendio. Columnas obligatorias `id`, `inicio`, `lat`, `lon`; opcionales `deteccion`, `superficie_ha`, `causa`. Fechas en hora local (`AAAA-MM-DD HH:MM`).
- `escenario_v1/`: sectores, estaciones y flota que se generan en la primera ejecución y se reutilizan después. Para regenerar los sectores, borrar `escenario_v1/sectores.csv`.
- La versión actual de `igniciones.csv` se generó desde NASA FIRMS (VIIRS S-NPP, VIIRS NOAA-20 y MODIS, 2021-2025) con `python -m ecoalert.firms --entrada ../firms --salida data/igniciones.csv`. La hora de inicio es la primera detección satelital, posterior a la ignición real, y la columna `deteccion` queda vacía. Se reemplaza por el registro de CONAF cuando esté disponible.
