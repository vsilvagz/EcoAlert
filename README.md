# EcoAlert

Simula el monitoreo preventivo de incendios forestales con una flota de drones en la Región de Valparaíso.

La simulación combina riesgo histórico CONAF, pronóstico climático horario, estaciones de carga fijas y restricciones de batería. En cada ciclo horario un modelo MILP (Gurobi) decide si cada dron monitorea un sector, carga o espera, con horizonte rodante de 6 horas. Un simulador aplica la primera decisión con el clima observado y evalúa qué igniciones habría detectado la flota.

## Modos de ejecución

- **Operación:** pronóstico actual de Open-Meteo desde la hora presente. El simulador usa el mismo pronóstico, porque no existe clima observado futuro.
- **Backtest:** reproduce un período pasado desde T0. La política usa el pronóstico archivado de Open-Meteo (Historical Forecast o Previous Runs) y el simulador usa el reanálisis ERA5.

Las igniciones se leen desde `data/igniciones.csv` si existe; si no, se generan igniciones sintéticas independientes de la política. Con registro de igniciones, en backtest los sectores y su riesgo se calculan solo con temporadas anteriores a la evaluada.

## Estructura

```text
app.py              Interfaz Streamlit
ecoalert/           Lógica del modelo, independiente de la interfaz
  config.py         Parámetros y rutas
  riesgo.py         Riesgo histórico CONAF y construcción de sectores
  flota.py          Estaciones de carga y drones
  clima.py          Pronóstico, clima observado y riesgo climático
  red.py            Nodos, distancias y estado inicial
  prioridad.py      Prioridad operacional y parámetros por ciclo
  solver.py         Modelo MILP
  simulacion.py     Horizonte rodante y simulador de la flota
  igniciones.py     Igniciones (registro o sintéticas) y modelo de detección
  resultados.py     Tablas, métricas y exportación
  graficos.py       Figuras del mapa, panel técnico y métricas
data/               Datos de entrada y escenario congelado (data/escenario_v1)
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
