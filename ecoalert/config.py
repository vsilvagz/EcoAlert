# Parámetros generales: horizonte, pesos de prioridad, restricciones climáticas, batería y rutas de datos.

import os
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

# Licencia Gurobi (WLS) en la carpeta del proyecto
GUROBI_LIC_PATH = BASE_DIR / "gurobi.lic"
if not GUROBI_LIC_PATH.exists():
    raise FileNotFoundError(f"No se encontró la licencia Gurobi en {GUROBI_LIC_PATH}")
os.environ["GRB_LICENSE_FILE"] = str(GUROBI_LIC_PATH)

MAPA_RIESGO_PATH = BASE_DIR / "data" / "mapas.geojson"
CONAF_RIESGO_PATH = BASE_DIR / "data" / "riesgo_historico_conaf.csv"

# Registro de igniciones (opcional). CSV con columnas id, inicio, lat, lon y, opcionalmente,
# deteccion, superficie_ha y causa; fechas en hora local.
IGNICIONES_PATH = BASE_DIR / "data" / "igniciones.csv"

# Escenario congelado: sectores, estaciones y flota que se reutilizan entre ejecuciones.
ESCENARIO_DIR = BASE_DIR / "data" / "escenario_v1"

# Carpeta de resultados local
OUTPUT_DIR_RESULTADOS = str(BASE_DIR / "resultados")

CONFIG = {
    # "operacion": pronóstico actual desde la hora presente.
    # "backtest": reproduce un período pasado desde T0 con la información disponible en cada hora.
    "MODO": "operacion",
    "T0": None,  # en backtest, hora local de inicio, p. ej. "2024-02-01 00:00"

    # Pronóstico que usa la política en backtest:
    # "historical_forecast": primeras horas de cada corrida archivada (desde 2021-2022).
    # "previous_day1": valor pronosticado 24 h antes (Previous Runs API).
    "FUENTE_PRONOSTICO_BACKTEST": "historical_forecast",

    # Tasa de igniciones sintéticas cuando no hay registro de igniciones
    # (~200 incendios por temporada en ~2.190 h de verano dentro del área operativa).
    "TASA_IGNICIONES_SINTETICAS_HORA": 0.09,

    # Modelo de detección
    "RADIO_DETECCION_M": 3000,      # distancia máxima entre el punto ancla del sector y la ignición
    "DEMORA_VISIBILIDAD_MIN": 10,   # minutos desde la ignición hasta que el humo es visible
    "VENTANA_DETECCION_H": 6,       # pasado este plazo la ignición cuenta como no detectada
    "PROB_DETECCION": 0.9,          # probabilidad de detectar si el dron llega dentro de la ventana

    # Cobertura temporal de las capas de riesgo, para advertir fuga de información en backtest
    "TEMPORADAS_CAPA_AMENAZA": None,  # p. ej. ("2017-2018", "2021-2022"); None = desconocidas
    "ANIO_FIN_RIESGO_COMUNAL": 2024,  # el CSV comunal de CONAF cubre 1985-2024

    # Si es True, los sectores se leen desde ESCENARIO_DIR cuando existen
    "USAR_ESCENARIO_CONGELADO": True,

    # Pronóstico horario desde Open-Meteo Forecast API.
    # Se consulta al momento de ejecutar la simulación y se usa como
    # horizonte climático para la simulación operacional.
    "CLIMATE_MODE": "forecast_horizonte",
    "FORECAST_DAYS": 5,
    "TIMEZONE": "America/Santiago",

    # Cada k representa una hora operacional.
    "DELTA_MIN": 60,

    # Horizonte rodante: planifica 6 horas, ejecuta solo la primera.
    "HORIZON": 6,

    # 3 días completos hora a hora.
    "K_SIM": 72,

    # Estaciones de carga fijas.
    "N_HUBS": 4,

    # --------------------------------------------------------
    # Prioridad operacional
    # --------------------------------------------------------
    # El histórico CONAF entrega el riesgo territorial base. La decisión
    # hora a hora también considera clima, tiempo sin monitoreo y operación reciente.
    "PESO_RIESGO_HIST": 0.20,
    "PESO_RIESGO_CLIMA": 0.32,
    "PESO_AGE": 0.38,
    "PESO_VULNERABILIDAD": 0.10,
    "AGE_NORMALIZACION_MIN": 240.0,
    "UMBRAL_ABANDONO_MIN": 180.0,
    "BOOST_ABANDONO_MAX": 0.25,
    "VENTANA_RECIEN_MONITOREADO_MIN": 60.0,
    "PENALIZACION_RECIENTE": 0.10,
    "PRIORITY_THRESHOLD": 0.50,

    # --------------------------------------------------------
    # Deuda operacional
    # --------------------------------------------------------
    # 120 min: alerta temprana solo si el sector ya tiene prioridad alta.
    # 180 min: deuda operacional base.
    # 240 min: deuda crítica por abandono prolongado.
    "DEUDA_ALERTA_TEMPRANA_MIN": 120.0,
    "DEUDA_OPERACIONAL_MIN": 180.0,
    "DEUDA_CRITICA_MIN": 240.0,
    "DEUDA_PRIORIDAD_MIN": 0.60,
    "DEUDA_RELATIVA_SLA": 0.75,
    "GAMMA_DEUDA_NO_ATENDIDA": 1800.0,
    "BETA_DEUDA_MONITOR": 45.0,

    # --------------------------------------------------------
    # Pesos de la función objetivo del solver
    # --------------------------------------------------------
    "LAMBDA_TRAVEL": 0.040,
    "MU_SLACK": 260.0,
    "ETA_BATTERY_DEFICIT": 0.22,
    "BETA_MONITORING_REWARD": 30.0,
    "BETA_CRITICAL_REWARD": 16.0,
    "URGENT_PRIORITY_THRESHOLD": 0.60,
    "GAMMA_URGENT_MISS": 650.0,
    "BIG_M": 10000.0,

    # --------------------------------------------------------
    # Condiciones meteorológicas operacionales
    # --------------------------------------------------------
    "MAX_WIND_KMH": 42.0,
    "MAX_PRECIP_MM": 5.0,

    # --------------------------------------------------------
    # SLA técnico para auditoría del modelo
    # --------------------------------------------------------
    # Se usa en el panel y en la penalización interna, pero no en el hover
    # principal del mapa operativo.
    "SLA_BASE_MIN": 360.0,
    "SLA_REDUCCION_RIESGO_MIN": 180.0,
    "SLA_MIN_MIN": 120.0,

    # --------------------------------------------------------
    # Gestión energética
    # --------------------------------------------------------
    "BATERIA_RESERVA_POST_MISION": 25.0,
    "BATERIA_UMBRAL_CARGA": 45.0,
    "BATERIA_FORZAR_CARGA": 30.0,
    "BATERIA_OBJETIVO_OPERACIONAL": 70.0,
    "BATERIA_MIN_SALIDA_NORMAL": 55.0,
    "BATERIA_MIN_SALIDA_URGENTE": 35.0,
    "MAX_VUELOS_CONSECUTIVOS": 2,
    "PENALIZACION_USO_RECIENTE_DRON": 7.0,
    "PENALIZACION_BATERIA_MEDIA": 10.0,
    "PENALIZACION_BATERIA_BAJA": 22.0,
    "CARGA_POR_HORA_DEFAULT": 38.0,

    # Reproducibilidad de componentes simuladas.
    "SEED": 11,

    # Exportación mínima.
    "EXPORTAR_RESULTADOS": True,
    "OUTPUT_DIR": OUTPUT_DIR_RESULTADOS,
}

CONFIG_MAPA = {
    "BBOX_OPERATIVO": (-71.72, -33.35, -71.17, -32.70),
    "N_SECTORES": 25,
    "RADIO_OPERATIVO_M": 3000,
    "CRS_METRICO": 32719,
    "PESO_MAPA": 0.70,
    "PESO_COMUNAL": 0.30,
    "VULNERABILIDAD_DEFAULT": 0.70,
    "USAR_GEOCODIFICACION": True,
    "SCORE_GRID_CODE": {2: 0.2, 3: 0.4, 4: 0.6, 5: 0.8, 6: 1.0},
}


def obtener_t0(config):
    """Hora de inicio de la simulación: T0 en backtest, la hora local actual en operación."""
    if config.get("MODO") == "backtest":
        if not config.get("T0"):
            raise ValueError("En modo backtest se debe definir CONFIG['T0'].")
        return pd.Timestamp(config["T0"]).floor("h")
    return pd.Timestamp.now(tz=config["TIMEZONE"]).floor("h").tz_localize(None)
