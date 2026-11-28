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

# Detecciones GOES-East (CSV de descargar_goes.py) para adelantar la hora de inicio de las
# igniciones de FIRMS. Si la carpeta no existe o está vacía, se usa solo FIRMS.
GOES_DIR = BASE_DIR / "data" / "goes"

# Eventos FIRMS sin modificar (salida de ecoalert.firms). ecoalert.registro los combina con GOES
# y escribe IGNICIONES_PATH.
IGNICIONES_FIRMS_PATH = BASE_DIR / "data" / "igniciones_firms.csv"

# Escenario congelado: sectores, estaciones y flota que se reutilizan entre ejecuciones.
ESCENARIO_DIR = BASE_DIR / "data" / "escenario"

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

    # Representación del territorio:
    # "sectores": 25 puntos ancla; cada salida va a un sector y vuelve.
    # "grilla": celdas de 2 × RADIO_DETECCION_M (huella del dron); cada salida recorre una ruta
    #           de varias celdas elegida entre rutas candidatas (ver ecoalert/grilla.py y rutas.py).
    "REPRESENTACION": "sectores",
    "CELDAS_POR_PUNTO_CLIMA": 2,      # en grilla, bloques de 2 × 2 celdas comparten serie climática
    "N_RUTAS_POR_DRON": 30,           # rutas candidatas por dron y ciclo
    "FRACCIONES_RUTA": (1.0, 0.7, 0.45),  # largo de las rutas como fracción de la autonomía
    "RUTAS_PRIMERA_CELDA": 8,         # variantes que parten por cada una de las celdas más prioritarias

    # Política de despacho (ver ecoalert/politicas.py): "ecoalert" (MILP), "greedy" o "rotacion".
    # Las dos últimas son políticas de referencia para el backtest y requieren la grilla.
    "POLITICA": "ecoalert",

    # Backtest por temporada (python -m ecoalert.backtest): período simulado de cada temporada,
    # desde el primer día de BACKTEST_MES_INICIO hasta el último de BACKTEST_MES_FIN.
    "BACKTEST_MES_INICIO": 10,
    "BACKTEST_MES_FIN": 3,

    # Modelo de detección
    "RADIO_DETECCION_M": 3000,      # radio de detección del dron; en grilla, la celda mide 2 × este radio
    "DEMORA_VISIBILIDAD_MIN": 10,   # minutos desde la ignición hasta que el humo es visible
    "VENTANA_DETECCION_H": 6,       # pasado este plazo la ignición cuenta como no detectada
    "PROB_DETECCION": 0.9,          # probabilidad de detectar si el dron llega dentro de la ventana

    # Ajuste del inicio de las igniciones con GOES-East (ver ecoalert/goes.py)
    "USAR_GOES": True,
    "GOES_RADIO_KM": 5.0,             # píxel de ~2-3 km más el avance del incendio hasta la pasada de FIRMS
    "GOES_MAX_BRECHA_H": 2.0,         # brecha máxima entre detecciones GOES de un mismo foco
    "GOES_VENTANA_PREVIA_H": 12.0,    # cuánto antes de FIRMS se buscan detecciones GOES
    "GOES_VENTANA_POSTERIOR_MIN": 30, # tolerancia si GOES detecta poco después de FIRMS
    "GOES_DIAS_FUENTE_FIJA": 10,      # píxel GOES detectado en tantos días distintos = fuente fija

    # Registro combinado de igniciones (ver ecoalert/registro.py)
    "FUENTE_FIJA_CELDA_GRADOS": 0.01, # celda (~1 km) para identificar fuentes térmicas fijas en FIRMS
    "FUENTE_FIJA_MIN_MESES": 6,       # meses distintos con eventos para considerar fija una celda
    "GOES_FOCO_RADIO_KM": 5.0,        # distancia máxima entre píxeles GOES de un mismo foco
    "GOES_FOCO_BRECHA_H": 6.0,        # brecha máxima entre detecciones GOES de un mismo foco
    "GOES_FOCO_VENTANA_FIRMS_H": 12.0,# ventana para buscar un evento FIRMS que corresponda al foco
    "GOES_FOCO_MIN_IMAGENES": 3,      # imágenes con detección para incluir un foco solo GOES

    # Cobertura temporal de las capas de riesgo, para advertir fuga de información en backtest
    # Capa "Amenaza por Incendio Forestal" (SENAPRED, ex ONEMI; datos CONAF): densidad de incendios
    # en las temporadas 2014-2015 a 2018-2019 (Geoportal de Chile; Datos para Resiliencia,
    # doi:10.71578/RQLVAG).
    "TEMPORADAS_CAPA_AMENAZA": ("2014-2015", "2018-2019"),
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

    # Tamaño de la flota: los drones se reparten en las estaciones según ecoalert/flota.FLOTA_BASE
    # (6 = flota base). Cada estación tiene un puesto de carga por dron, con un mínimo de 2.
    "N_DRONES": 6,

    # --------------------------------------------------------
    # Prioridad operacional
    # --------------------------------------------------------
    # El histórico CONAF entrega el riesgo territorial base. La decisión
    # hora a hora también considera clima, tiempo sin monitoreo y operación reciente.
    # La vulnerabilidad comunal no se usa: casi no varía entre celdas, duplica la información del
    # índice comunal y empuja hacia zonas pobladas, donde la detección por personas es más rápida.
    # Los otros tres pesos conservan sus proporciones y suman 1.
    "PESO_RIESGO_HIST": 0.22,
    "PESO_RIESGO_CLIMA": 0.36,
    "PESO_AGE": 0.42,
    "PESO_VULNERABILIDAD": 0.0,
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
    "BIG_M": 10000.0,                 # mínimo; se eleva en cada ciclo si alguna celda lleva más tiempo sin monitoreo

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
    "PESO_MAPA": 0.70,      # sectores: riesgo histórico = PESO_MAPA × mapa + PESO_COMUNAL × índice comunal
    "PESO_COMUNAL": 0.30,
    # Celdas (grilla): riesgo histórico = PESO_MAPA_CELDAS × mapa de amenaza + PESO_DENSIDAD_CELDAS ×
    # densidad de igniciones previas, ambos en escala 0-1. Igual en operación y en backtest.
    "PESO_MAPA_CELDAS": 0.5,
    "PESO_DENSIDAD_CELDAS": 0.5,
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
