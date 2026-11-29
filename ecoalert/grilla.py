# Grilla de celdas para la representación "grilla" del territorio.
#
# Cada celda es un cuadrado de lado 2 × RADIO_DETECCION_M (la huella del dron, como en Puech et al.,
# 2026): un dron que pasa por el centro de la celda la observa completa. Las celdas cumplen el mismo
# papel que los sectores en el resto del modelo (prioridad, tiempo sin monitoreo, clima), pero una
# salida puede recorrer varias (ver rutas.py).

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from ecoalert.config import CONFIG, CONFIG_MAPA

FRACCION_TIERRA_MIN = 0.05


def _marco_metrico():
    lon0, lat0, lon1, lat1 = CONFIG_MAPA["BBOX_OPERATIVO"]
    return gpd.GeoSeries([box(lon0, lat0, lon1, lat1)], crs=4326).to_crs(CONFIG_MAPA["CRS_METRICO"]).total_bounds


def celdas_base(capa_riesgo, igniciones_previas=None, config=CONFIG):
    """
    Celdas del área operativa que tocan zonas con amenaza de incendio (aproximación de tierra
    combustible) o que contienen igniciones previas. Devuelve un GeoDataFrame en CRS métrico.
    """
    lado = 2 * config["RADIO_DETECCION_M"]
    x0, y0, x1, y1 = _marco_metrico()
    xs = np.arange(x0, x1, lado)
    ys = np.arange(y0, y1, lado)
    filas = [(i, j, x, y) for j, y in enumerate(ys) for i, x in enumerate(xs)]
    celdas = gpd.GeoDataFrame(
        {"col": [f[0] for f in filas], "fila": [f[1] for f in filas],
         "x_min": [f[2] for f in filas], "y_min": [f[3] for f in filas]},
        geometry=[box(x, y, x + lado, y + lado) for _, _, x, y in filas],
        crs=CONFIG_MAPA["CRS_METRICO"],
    )
    celdas["x_max"] = celdas["x_min"] + lado
    celdas["y_max"] = celdas["y_min"] + lado

    tierra = capa_riesgo.geometry.union_all()
    celdas["frac_con_dato_mapa"] = celdas.geometry.intersection(tierra).area / lado**2

    con_igniciones = np.zeros(len(celdas), dtype=bool)
    if igniciones_previas is not None and len(igniciones_previas):
        pts = gpd.GeoSeries(
            gpd.points_from_xy(igniciones_previas["lon"], igniciones_previas["lat"]), crs=4326
        ).to_crs(CONFIG_MAPA["CRS_METRICO"])
        col = ((pts.x - x0) // lado).astype(int)
        fila = ((pts.y - y0) // lado).astype(int)
        ocupadas = set(zip(col, fila))
        con_igniciones = np.array([(c, f) in ocupadas for c, f in zip(celdas["col"], celdas["fila"])])
    celdas["con_igniciones_previas"] = con_igniciones
    return celdas[(celdas["frac_con_dato_mapa"] > FRACCION_TIERRA_MIN) | con_igniciones].reset_index(drop=True)


def riesgo_desde_mapa(celdas, capa_riesgo):
    """Promedio del puntaje de amenaza ponderado por área dentro de cada celda (sin polígono = 0)."""
    valores = []
    for geom in celdas.geometry:
        inter = capa_riesgo[capa_riesgo.intersects(geom)]
        a = inter.geometry.intersection(geom).area
        valores.append(float((a * inter["score"]).sum() / geom.area))
    return np.array(valores)


def riesgo_desde_igniciones(celdas, igniciones_previas):
    """Densidad de igniciones previas suavizada con un kernel gaussiano de una celda, máximo 1."""
    pts = gpd.GeoSeries(
        gpd.points_from_xy(igniciones_previas["lon"], igniciones_previas["lat"]), crs=4326
    ).to_crs(CONFIG_MAPA["CRS_METRICO"])
    cx = ((celdas["x_min"] + celdas["x_max"]) / 2).values
    cy = ((celdas["y_min"] + celdas["y_max"]) / 2).values
    lado = (celdas["x_max"] - celdas["x_min"]).iloc[0]
    dens = np.exp(-((cx[:, None] - pts.x.values[None, :])**2 + (cy[:, None] - pts.y.values[None, :])**2)
                  / (2 * lado**2)).sum(axis=1)
    return dens / dens.max() if dens.max() > 0 else dens


def construir_celdas(capa_riesgo, igniciones_previas=None, config=CONFIG):
    """
    Celdas con las mismas columnas que los sectores (más límites y punto de clima).

    Riesgo histórico = PESO_MAPA_CELDAS × mapa de amenaza + PESO_DENSIDAD_CELDAS × densidad de
    igniciones previas, ambos reescalados a 0-1, y la suma reescalada para que su máximo sea 1. En backtest, las igniciones previas son las
    anteriores a la temporada evaluada; en operación, todo el registro. El mapa de amenaza usa
    las temporadas 2014-2015 a 2018-2019, anteriores a los períodos de evaluación. Sin igniciones
    previas, el riesgo histórico es solo el mapa.
    """
    from ecoalert.riesgo import (
        ALIAS_COMUNA, COLUMNAS_SECTORES, VULNERABILIDAD_COMUNA_REF, comuna_mas_cercana,
        normalizar_texto,
    )

    celdas = celdas_base(capa_riesgo, igniciones_previas, config)
    # Puntaje de amenaza promedio de la celda, reescalado para que la celda más amenazada valga 1.
    mapa = riesgo_desde_mapa(celdas, capa_riesgo)
    celdas["riesgo_mapa"] = mapa / mapa.max() if mapa.max() > 0 else mapa

    centros = gpd.GeoSeries(celdas.geometry.centroid, crs=CONFIG_MAPA["CRS_METRICO"]).to_crs(4326)
    celdas["lat"] = centros.y.round(5).values
    celdas["lon"] = centros.x.round(5).values
    celdas["comuna"] = [comuna_mas_cercana(la, lo) for la, lo in zip(celdas["lat"], celdas["lon"])]
    celdas["comuna_key"] = celdas["comuna"].apply(normalizar_texto).replace(ALIAS_COMUNA)

    if igniciones_previas is not None and len(igniciones_previas):
        celdas["riesgo_densidad"] = riesgo_desde_igniciones(celdas, igniciones_previas)
        pts = gpd.GeoSeries(
            gpd.points_from_xy(igniciones_previas["lon"], igniciones_previas["lat"]), crs=4326
        ).to_crs(CONFIG_MAPA["CRS_METRICO"])
        px, py = pts.x.values, pts.y.values
        celdas["n_igniciones_previas"] = [
            int(((px >= r.x_min) & (px < r.x_max) & (py >= r.y_min) & (py < r.y_max)).sum())
            for r in celdas.itertuples()
        ]
        peso_mapa, peso_densidad = CONFIG_MAPA["PESO_MAPA_CELDAS"], CONFIG_MAPA["PESO_DENSIDAD_CELDAS"]
    else:
        celdas["riesgo_densidad"] = 0.0
        celdas["n_igniciones_previas"] = np.nan
        peso_mapa, peso_densidad = 1.0, 0.0
    combinado = peso_mapa * celdas["riesgo_mapa"] + peso_densidad * celdas["riesgo_densidad"]
    # Reescalado para que la celda de mayor riesgo valga 1, como cada componente por separado.
    celdas["riesgo_hist_base"] = combinado / combinado.max() if combinado.max() > 0 else combinado
    celdas["riesgo_hist"] = celdas["riesgo_hist_base"].clip(0, 1)

    celdas["vulnerabilidad"] = (
        celdas["comuna_key"].map(VULNERABILIDAD_COMUNA_REF)
        .fillna(CONFIG_MAPA["VULNERABILIDAD_DEFAULT"]).round(2)
    )
    celdas = celdas.sort_values(["fila", "col"], ascending=[False, True]).reset_index(drop=True)
    celdas["sector_id"] = [f"C{i + 1:03d}" for i in range(len(celdas))]
    rep = celdas.groupby("comuna").cumcount() + 1
    celdas["nombre"] = celdas["comuna"] + " - celda " + rep.astype(str)
    bloque = config["CELDAS_POR_PUNTO_CLIMA"]
    celdas["punto_clima"] = [f"P{c // bloque:02d}-{f // bloque:02d}" for c, f in zip(celdas["col"], celdas["fila"])]

    for c in COLUMNAS_SECTORES:
        if c not in celdas:
            celdas[c] = np.nan
    extra = ["col", "fila", "x_min", "x_max", "y_min", "y_max", "punto_clima", "riesgo_densidad",
             "n_igniciones_previas"]
    return pd.DataFrame(celdas.drop(columns="geometry"))[COLUMNAS_SECTORES + extra]
