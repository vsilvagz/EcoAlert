# EcoAlert

Simula el monitoreo preventivo de incendios forestales con una flota de drones en la Región de Valparaíso.

La simulación combina riesgo histórico, pronóstico climático horario, estaciones de carga fijas y restricciones de batería. El territorio se divide en celdas de 6 km, del tamaño del área que observa un dron, y cada salida recorre una ruta de varias celdas dentro de su autonomía. En cada ciclo horario un modelo MILP (Gurobi) decide si cada dron sale a una ruta, carga o espera, con horizonte rodante de 6 horas. Un simulador aplica la primera decisión con el clima observado y evalúa qué igniciones habría detectado la flota.

La prioridad de cada celda combina su riesgo histórico (0,22), su riesgo climático (0,36) y el tiempo que lleva sin monitoreo (0,42); los pesos están en `ecoalert/config.py`. El riesgo histórico es, en partes iguales, el mapa de amenaza de SENAPRED (densidad de incendios CONAF 2014-2019) y la densidad de igniciones previas del registro.

El código conserva la representación anterior de 25 sectores (cada salida va a un sector y vuelve) para el análisis de cobertura (`analisis_cobertura.py` y `simulacion_patrullaje.py`), que justifica el uso de la grilla.

## Modos de ejecución

- **Operación:** pronóstico actual de Open-Meteo desde la hora presente. El simulador usa el mismo pronóstico, porque no existe clima observado futuro.
- **Backtest:** reproduce un período pasado desde T0. La política usa el pronóstico archivado de Open-Meteo (Historical Forecast o Previous Runs) y el simulador usa el reanálisis ERA5.

Las igniciones se leen desde `data/igniciones.csv`, el registro combinado de NASA FIRMS y GOES-East (ver `data/README.md`); si no existe, se generan igniciones sintéticas independientes de la política. En backtest, el riesgo histórico de las celdas usa solo igniciones anteriores a la temporada evaluada.

## Estructura

```text
app.py              Interfaz Streamlit
ecoalert/           Lógica del modelo, independiente de la interfaz
  config.py         Parámetros y rutas
  riesgo.py         Riesgo histórico y construcción de sectores o celdas
  grilla.py         Celdas de la grilla y su riesgo histórico
  flota.py          Estaciones de carga y drones
  clima.py          Pronóstico, clima observado y riesgo climático
  red.py            Nodos, distancias y estado inicial
  prioridad.py      Prioridad operacional y parámetros por ciclo
  rutas.py          Rutas candidatas de varias celdas (grilla)
  solver.py         Modelo MILP
  politicas.py      Políticas de despacho: EcoAlert (MILP) y políticas de referencia
  simulacion.py     Horizonte rodante y simulador de la flota
  igniciones.py     Igniciones (registro o sintéticas) y modelo de detección
  firms.py          Eventos de incendio desde NASA FIRMS
  goes.py           Ajuste del inicio de las igniciones con GOES-East
  registro.py       Registro combinado de igniciones (FIRMS + GOES)
  backtest.py       Backtest por temporada y comparación de políticas
  ajuste_pesos.py   Ajuste de los pesos de la prioridad con el backtest
  resultados.py     Tablas, métricas y exportación
  graficos.py       Figuras del mapa, panel técnico y métricas
analisis_cobertura.py     Cobertura del territorio según su representación y la ubicación de las estaciones
simulacion_patrullaje.py  Detección simulada con sectores y con grilla, según el tamaño de la flota
descargar_goes.py         Descarga de detecciones GOES-East desde Earth Engine
data/               Datos de entrada y escenario congelado (data/escenario)
assets/             Recursos de la interfaz
.streamlit/         Tema y opciones de Streamlit
```

## Instalación

Requiere Python 3.10 o superior.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Requiere una licencia de Gurobi: el archivo `gurobi.lic` debe estar en la raíz del proyecto (junto a `app.py`).

## Ejecución

```powershell
streamlit run app.py
```

La app tiene dos vistas:

- **Simulación:** modo (operación o backtest desde una fecha), política de despacho, número de drones y número de ciclos. Muestra el mapa operativo ciclo a ciclo, la cronología de igniciones, un panel técnico con los componentes de la prioridad, métricas y las tablas de datos.
- **Backtest por temporada:** resultados de `ecoalert.backtest` y `ecoalert.ajuste_pesos` (ver abajo).

## Backtest por temporada

Simula hora a hora el período de mayor actividad de cada temporada (por defecto, de octubre a marzo) con el registro de igniciones y la grilla, y compara tres políticas de despacho sobre las mismas igniciones, el mismo clima y el mismo modelo de detección:

- `ecoalert`: el MILP de horizonte rodante.
- `greedy`: misma prioridad y mismas rutas candidatas, pero cada dron toma en orden la ruta factible de mayor prioridad, sin optimizar ni anticipar.
- `rotacion`: igual que la anterior, pero la prioridad es solo el tiempo sin monitoreo (patrullaje parejo, sin información de riesgo).

```powershell
python -m ecoalert.backtest --temporadas 2023-2024 --solo-clima
python -m ecoalert.backtest --temporadas 2023-2024 2024-2025
```

Un período corto se indica con sus fechas, por ejemplo `--temporadas 2024-02-01_2024-02-10`. Con `--drones 6 12 18` se repite para varios tamaños de flota (los drones se reparten en las cuatro estaciones repitiendo el orden de la flota base de 6, con un puesto de carga por dron), y con `--pesos HIST CLIMA AGE` se usan otros pesos de prioridad.

El primer comando descarga el clima de la temporada (pronóstico archivado y ERA5) y lo guarda en `data/escenario/clima/`. Con `--pronostico era5` la política decide con el clima observado (pronóstico perfecto). Los resultados quedan en `resultados/backtest/`: `resumen.csv` (detección con intervalo de confianza de Wilson, detección en la primera hora, latencia, salidas y distancia), `comparacion.csv` (igniciones detectadas por una política y no por la otra, con la prueba exacta de McNemar) y el detalle por ignición y por hora. Una simulación interrumpida continúa desde el último día completo al volver a ejecutarla.

La detección se mide desde el `inicio` del registro, que es la primera detección satelital (GOES-East o FIRMS) y no la ignición real. Por eso la latencia medida es menor que la latencia real desde la ignición, y la simulación no acredita detecciones de la flota anteriores a la primera detección satelital.

Si en alguna hora el MILP no entrega solución, esa hora decide la política greedy y se informa en `horas_con_respaldo_greedy`.

## Ajuste de pesos

```powershell
python -m ecoalert.ajuste_pesos --procesos 4
python -m ecoalert.ajuste_pesos --politica ecoalert --mejores 3
```

El primero evalúa una grilla de pesos (riesgo histórico, clima y tiempo sin monitoreo, que suman 1) con la política greedy en las temporadas 2021-2022 y 2022-2023, que no se usan en la evaluación final; `--procesos` simula varias combinaciones en paralelo. El segundo confirma con el MILP las mejores combinaciones y los pesos actuales. El criterio es el tiempo promedio hasta la primera visita a la celda de cada ignición (las no visitadas en 6 h cuentan 6 h), y cada combinación se compara con los pesos actuales ignición por ignición, con un intervalo de confianza de 95 %. Los resultados quedan en `resultados/ajuste_pesos/`.

La vista "Backtest por temporada" de la app muestra los resultados del backtest y del ajuste.
