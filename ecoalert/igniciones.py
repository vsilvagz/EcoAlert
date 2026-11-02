# Igniciones exógenas (registro o sintéticas) y modelo de detección por sobrevuelo.

import zlib
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from ecoalert.config import CONFIG_MAPA
from ecoalert.red import distancia_km

COLUMNAS_IGNICIONES = ["ignicion_id", "inicio", "deteccion", "lat", "lon", "superficie_ha", "causa"]


def inicio_temporada(ts):
    """Inicio (1 de julio) de la temporada CONAF que contiene la fecha ts."""
    ts = pd.Timestamp(ts)
    anio = ts.year if ts.month >= 7 else ts.year - 1
    return pd.Timestamp(year=anio, month=7, day=1)


def cargar_igniciones(path):
    """
    Lee el registro de igniciones (CSV con columnas id, inicio, lat, lon y, opcionales,
    deteccion, superficie_ha y causa). Devuelve None si el archivo no existe.
    """
    path = Path(path)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    faltan = {"id", "inicio", "lat", "lon"} - set(df.columns)
    if faltan:
        raise ValueError(f"Al registro de igniciones le faltan columnas: {sorted(faltan)}")
    df = df.rename(columns={"id": "ignicion_id"})
    df["ignicion_id"] = df["ignicion_id"].astype(str)
    df["inicio"] = pd.to_datetime(df["inicio"])
    df["deteccion"] = pd.to_datetime(df["deteccion"]) if "deteccion" in df else pd.NaT
    for c in ["superficie_ha", "causa"]:
        if c not in df:
            df[c] = np.nan
    return df.sort_values("inicio").reset_index(drop=True)


def uniforme_determinista(*partes):
    """Número fijo en [0, 1) por combinación de claves, para que todas las políticas enfrenten los mismos sorteos."""
    return zlib.crc32("|".join(map(str, partes)).encode("utf-8")) / 2**32


def punto_aleatorio_en(geom, rng, intentos=1000):
    """Punto uniforme dentro de un polígono por muestreo de rechazo."""
    minx, miny, maxx, maxy = geom.bounds
    for _ in range(intentos):
        x, y = rng.uniform(minx, maxx), rng.uniform(miny, maxy)
        if shapely.contains_xy(geom, x, y):
            return x, y
    p = geom.representative_point()
    return p.x, p.y


def generar_igniciones_sinteticas(capa_riesgo, clima_obs_df, t0, n_horas, config):
    """
    Genera igniciones antes de simular, sin depender de las decisiones de la política.
    La ubicación es proporcional a amenaza × área de cada celda de la capa de riesgo y la
    frecuencia horaria es proporcional al riesgo climático observado de esa hora.
    """
    rng = np.random.default_rng(config["SEED"] + 2026)
    capa = capa_riesgo[capa_riesgo["score"] > 0]
    pesos = (capa["score"] * capa.geometry.area).values
    pesos = pesos / pesos.sum()

    riesgo_hora = clima_obs_df.groupby("datetime")["riesgo_climatico"].mean()
    factor_medio = 0.5 + float(riesgo_hora.mean())
    filas = []
    for i in range(n_horas):
        hora = t0 + pd.Timedelta(hours=i)
        factor = 0.5 + float(riesgo_hora.get(hora, riesgo_hora.mean()))
        n = rng.poisson(config["TASA_IGNICIONES_SINTETICAS_HORA"] * factor / factor_medio)
        for _ in range(n):
            celda = capa.geometry.iloc[rng.choice(len(capa), p=pesos)]
            x, y = punto_aleatorio_en(celda, rng)
            filas.append({"x": x, "y": y, "inicio": hora + pd.Timedelta(minutes=float(rng.uniform(0, 60)))})

    if not filas:
        return pd.DataFrame(columns=COLUMNAS_IGNICIONES)
    pts = gpd.GeoSeries(
        gpd.points_from_xy([f["x"] for f in filas], [f["y"] for f in filas]), crs=capa_riesgo.crs
    ).to_crs(4326)
    return pd.DataFrame({
        "ignicion_id": [f"S{i + 1:04d}" for i in range(len(filas))],
        "inicio": [f["inicio"] for f in filas],
        "deteccion": pd.NaT,
        "lat": pts.y.values,
        "lon": pts.x.values,
        "superficie_ha": np.nan,
        "causa": "sintética",
    })[COLUMNAS_IGNICIONES]


def preparar_igniciones(t0, n_horas, config, igniciones_hist, capa_riesgo, clima_obs_df, sectores_df):
    """
    Igniciones del período simulado (registro o sintéticas) y, para cada una, los sectores
    cuyo punto ancla está dentro del radio de detección. Devuelve (igniciones, fuente).
    """
    fin = t0 + pd.Timedelta(hours=n_horas)
    if igniciones_hist is not None:
        bbox = CONFIG_MAPA["BBOX_OPERATIVO"]
        ign = igniciones_hist[
            (igniciones_hist["inicio"] >= t0) & (igniciones_hist["inicio"] < fin)
            & igniciones_hist["lon"].between(bbox[0], bbox[2])
            & igniciones_hist["lat"].between(bbox[1], bbox[3])
        ].copy()
        fuente = "registro de igniciones"
    else:
        ign = generar_igniciones_sinteticas(capa_riesgo, clima_obs_df, t0, n_horas, config)
        fuente = "igniciones sintéticas exógenas"

    ign = ign.reset_index(drop=True)
    ign["inicio"] = pd.to_datetime(ign["inicio"])
    radio_km = config["RADIO_DETECCION_M"] / 1000.0
    ign["sectores_alcanzables"] = [
        sectores_df["sector_id"].values[
            distancia_km(sectores_df["lat"].values, sectores_df["lon"].values, r.lat, r.lon) <= radio_km
        ].tolist()
        for r in ign.itertuples()
    ]
    ign["alcanzable"] = [len(x) > 0 for x in ign["sectores_alcanzables"]]
    # Igniciones cuya ventana de detección termina antes del fin de la simulación
    ign["ventana_completa"] = ign["inicio"] + pd.Timedelta(hours=config["VENTANA_DETECCION_H"]) <= fin
    return ign, fuente


def detectar_igniciones(salidas_k, igniciones, detectadas, config):
    """
    Registra en `detectadas` las igniciones que alguna salida ejecutada sobrevuela dentro
    de la ventana de detección. Devuelve los eventos de detección del ciclo.
    """
    eventos = []
    demora = pd.Timedelta(minutes=config["DEMORA_VISIBILIDAD_MIN"])
    ventana = pd.Timedelta(hours=config["VENTANA_DETECCION_H"])
    for s in salidas_k:
        if s["cancelada_clima"]:
            continue
        for r in igniciones.itertuples():
            if r.ignicion_id in detectadas or s["sector"] not in r.sectores_alcanzables:
                continue
            if not (r.inicio + demora <= s["hora_llegada"] <= r.inicio + ventana):
                continue
            if uniforme_determinista(config["SEED"], r.ignicion_id, s["sector"], s["k"]) >= config["PROB_DETECCION"]:
                continue
            latencia = (s["hora_llegada"] - r.inicio).total_seconds() / 60
            anticipacion = (
                (r.deteccion - s["hora_llegada"]).total_seconds() / 60 if pd.notna(r.deteccion) else np.nan
            )
            detectadas[r.ignicion_id] = {
                "hora_deteccion_ecoalert": s["hora_llegada"],
                "dron": s["dron"],
                "sector_deteccion": s["sector"],
                "latencia_min": latencia,
                "anticipacion_conaf_min": anticipacion,
            }
            eventos.append({
                "ignicion_id": r.ignicion_id,
                "sector_id": s["sector"],
                "dron": s["dron"],
                "tipo_evento": "deteccion",
                "latencia_min": latencia,
            })
    return eventos


def evaluar_igniciones(igniciones, detectadas):
    """Une las igniciones del período con el resultado de su detección."""
    ev = igniciones.copy()
    ev["detectada"] = ev["ignicion_id"].isin(list(detectadas))
    columnas = ["hora_deteccion_ecoalert", "dron", "sector_deteccion", "latencia_min", "anticipacion_conaf_min"]
    if detectadas:
        det = pd.DataFrame.from_dict(detectadas, orient="index")[columnas]
        ev = ev.merge(det, left_on="ignicion_id", right_index=True, how="left")
    else:
        for c in columnas:
            ev[c] = np.nan
    return ev
