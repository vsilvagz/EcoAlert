# Riesgo histórico comunal desde registros CONAF y construcción de sectores de monitoreo,
# desde el mapa de amenaza o, en backtest, desde igniciones anteriores a la temporada evaluada.

import hashlib
import re
import time
import unicodedata

import numpy as np
import pandas as pd
import geopandas as gpd
import requests
from shapely.geometry import Point
from sklearn.cluster import KMeans

from ecoalert.config import (
    CONFIG, CONFIG_MAPA, CONAF_RIESGO_PATH, MAPA_RIESGO_PATH,
    ESCENARIO_DIR, IGNICIONES_PATH, obtener_t0,
)
from ecoalert.igniciones import cargar_igniciones, inicio_temporada

# Respaldo offline para asignar comuna (centro urbano aproximado).
COMUNAS_REF = pd.DataFrame([
    ("Valparaíso", -33.046, -71.620), ("Viña del Mar", -33.024, -71.552),
    ("Concón", -32.925, -71.515),     ("Quilpué", -33.047, -71.442),
    ("Villa Alemana", -33.042, -71.373), ("Limache", -33.010, -71.267),
    ("Olmué", -32.996, -71.187),      ("Quillota", -32.880, -71.249),
    ("La Cruz", -32.826, -71.234),    ("Calera", -32.787, -71.207),
    ("Hijuelas", -32.798, -71.144),   ("Nogales", -32.735, -71.216),
    ("Quintero", -32.782, -71.531),   ("Puchuncaví", -32.726, -71.415),
    ("Casablanca", -33.319, -71.409), ("Algarrobo", -33.368, -71.668),
], columns=["comuna", "lat", "lon"])

VULNERABILIDAD_COMUNA_REF = {
    "VALPARAISO": 0.81, "VINA DEL MAR": 0.85, "QUILPUE": 0.76, "VILLA ALEMANA": 0.70,
    "LIMACHE": 0.72, "OLMUE": 0.75, "CONCON": 0.65, "QUINTERO": 0.62,
    "PUCHUNCAVI": 0.64, "CASABLANCA": 0.76,
}

# Nombres alternativos que aparecen en CONAF u OpenStreetMap.
ALIAS_COMUNA = {
    "LA CALERA": "CALERA", "CON-CON": "CONCON", "CON CON": "CONCON",
    "LLAY-LLAY": "LLAILLAY",
}


def normalizar_texto(s):
    """Normaliza texto para cruces por comuna."""
    s = str(s).strip().upper()
    s = "".join(
        c for c in unicodedata.normalize("NFD", s)
        if unicodedata.category(c) != "Mn"
    )
    s = re.sub(r"\s+", " ", s)
    return s


def cargar_riesgo_conaf(path=CONAF_RIESGO_PATH):
    conaf_riesgo_df = pd.read_csv(path)

    conaf_riesgo_df["comuna_key"] = conaf_riesgo_df["comuna_key"].apply(normalizar_texto)

    conaf_riesgo_df = conaf_riesgo_df.sort_values(
        "riesgo_hist_conaf",
        ascending=False
    ).reset_index(drop=True)

    return conaf_riesgo_df


def consolidar_conaf(conaf_riesgo_df):
    """Une comunas duplicadas por ortografía y recalcula los índices."""
    df = conaf_riesgo_df.copy()
    df["comuna_key"] = df["comuna_key"].apply(normalizar_texto).replace(ALIAS_COMUNA)
    df = (
        df.groupby("comuna_key", as_index=False)
          .agg(n_incendios_total=("n_incendios_total", "sum"),
               sup_afectada_total_ha=("sup_afectada_total_ha", "sum"),
               temporadas_con_registro=("temporadas_con_registro", "max"))
    )
    df["ocurrencia_norm"] = df["n_incendios_total"] / df["n_incendios_total"].max()
    df["dano_norm"] = df["sup_afectada_total_ha"] / df["sup_afectada_total_ha"].max()
    df["riesgo_hist_conaf"] = 0.5 * df["ocurrencia_norm"] + 0.5 * df["dano_norm"]
    return df


def cargar_capa_riesgo(path, bbox, crs_metrico, score_map):
    capa = gpd.read_file(path).set_index("Id")
    capa = capa.cx[bbox[0]:bbox[2], bbox[1]:bbox[3]].to_crs(crs_metrico).copy()
    capa["score"] = capa["Grid code"].map(score_map).fillna(0.0)
    capa["area_km2"] = capa.geometry.area / 1e6
    return capa


def derivar_sectores_desde_mapa(capa, n_sectores, seed):
    """K-means ponderado sobre celdas Media/Alta, anclado a la celda más peligrosa."""
    cand = capa[capa["Peligrosidad"].isin(["Media", "Alta"])].copy()
    cand["px"] = cand.geometry.centroid.x
    cand["py"] = cand.geometry.centroid.y
    pesos = (cand["area_km2"].clip(upper=5.0) * cand["score"]).values

    km = KMeans(n_clusters=n_sectores, random_state=seed, n_init=20)
    cand["cluster"] = km.fit_predict(cand[["px", "py"]].values, sample_weight=pesos)

    filas = []
    for c in range(n_sectores):
        grupo = cand[cand["cluster"] == c].copy()
        cx, cy = km.cluster_centers_[c]
        grupo["d_centro"] = np.hypot(grupo["px"] - cx, grupo["py"] - cy)
        ancla = grupo.sort_values(["score", "d_centro"], ascending=[False, True]).iloc[0]
        filas.append({
            "cluster": c,
            "n_celdas_cluster": int(len(grupo)),
            "km2_alta_cluster": float(grupo.loc[grupo["Peligrosidad"] == "Alta", "area_km2"].sum()),
            "km2_media_cluster": float(grupo.loc[grupo["Peligrosidad"] == "Media", "area_km2"].sum()),
            "geometry": Point(ancla["px"], ancla["py"]),
        })
    return gpd.GeoDataFrame(filas, geometry="geometry", crs=capa.crs)


def indice_riesgo_mapa(punto, capa, radio_m):
    """Promedio ponderado por área del score en el radio; sin polígono = 0."""
    buf = punto.buffer(radio_m)
    inter = capa[capa.intersects(buf)]
    a = inter.geometry.intersection(buf).area
    return float((a * inter["score"]).sum() / buf.area), float(a.sum() / buf.area)


def comuna_por_geocodificacion(lat, lon):
    r = requests.get(
        "https://nominatim.openstreetmap.org/reverse",
        params={"lat": lat, "lon": lon, "format": "jsonv2", "zoom": 10},
        headers={"User-Agent": "EcoAlert"},
        timeout=20,
    )
    r.raise_for_status()
    ad = r.json().get("address", {})
    for k in ("municipality", "city", "town", "village"):
        if ad.get(k):
            return ad[k]
    return None


def comuna_mas_cercana(lat, lon):
    d = np.hypot(COMUNAS_REF["lat"] - lat, (COMUNAS_REF["lon"] - lon) * np.cos(np.radians(lat)))
    return COMUNAS_REF.loc[d.idxmin(), "comuna"]


def asignar_comuna(sectores_gdf, usar_geocodificacion):
    comunas = []
    for _, r in sectores_gdf.iterrows():
        comuna = None
        if usar_geocodificacion:
            try:
                comuna = comuna_por_geocodificacion(r["lat"], r["lon"])
                time.sleep(1.1)
            except Exception:
                comuna = None
        comunas.append(comuna or comuna_mas_cercana(r["lat"], r["lon"]))
    return comunas


COLUMNAS_SECTORES = [
    "sector_id", "nombre", "comuna", "lat", "lon",
    "riesgo_hist_base", "vulnerabilidad", "comuna_key",
    "n_incendios_total", "sup_afectada_total_ha", "ocurrencia_norm", "dano_norm",
    "riesgo_hist_conaf", "riesgo_mapa", "frac_con_dato_mapa", "riesgo_hist",
    "n_celdas_cluster", "km2_alta_cluster", "km2_media_cluster",
]


def nombrar_sectores(sectores):
    """Nombre legible por sector: comuna y número de núcleo cuando la comuna tiene varios."""
    rep = sectores.groupby("comuna").cumcount() + 1
    tot = sectores.groupby("comuna")["sector_id"].transform("count")
    return np.where(
        tot > 1,
        sectores["comuna"] + " - núcleo " + rep.astype(str),
        sectores["comuna"] + " - núcleo de riesgo",
    )


def construir_sectores_desde_mapa(capa_riesgo, conaf_riesgo_df):
    """Sectores desde el mapa de amenaza; riesgo histórico = mapa + índice comunal CONAF."""
    sectores_mapa = derivar_sectores_desde_mapa(capa_riesgo, CONFIG_MAPA["N_SECTORES"], CONFIG["SEED"])

    vals = sectores_mapa.geometry.apply(
        lambda p: pd.Series(indice_riesgo_mapa(p, capa_riesgo, CONFIG_MAPA["RADIO_OPERATIVO_M"]))
    )
    sectores_mapa["riesgo_mapa"] = vals[0]
    sectores_mapa["frac_con_dato_mapa"] = vals[1]

    ll = sectores_mapa.to_crs(4326)
    sectores_mapa["lat"] = ll.geometry.y.round(4)
    sectores_mapa["lon"] = ll.geometry.x.round(4)

    sectores_mapa = sectores_mapa.sort_values("riesgo_mapa", ascending=False).reset_index(drop=True)
    sectores_mapa["sector_id"] = [f"M{i + 1:02d}" for i in range(len(sectores_mapa))]
    sectores_mapa["comuna"] = asignar_comuna(sectores_mapa, CONFIG_MAPA["USAR_GEOCODIFICACION"])
    sectores_mapa["comuna_key"] = sectores_mapa["comuna"].apply(normalizar_texto).replace(ALIAS_COMUNA)
    sectores_mapa["nombre"] = nombrar_sectores(sectores_mapa)

    # Riesgo comunal CONAF consolidado + mezcla con el índice del mapa.
    conaf_consolidado_df = consolidar_conaf(conaf_riesgo_df)
    sectores_mapa = sectores_mapa.merge(
        conaf_consolidado_df[["comuna_key", "n_incendios_total", "sup_afectada_total_ha",
                              "ocurrencia_norm", "dano_norm", "riesgo_hist_conaf"]],
        on="comuna_key", how="left",
    )
    sectores_mapa["riesgo_hist_conaf"] = sectores_mapa["riesgo_hist_conaf"].fillna(0.0)
    sectores_mapa["riesgo_hist_base"] = sectores_mapa["riesgo_mapa"]
    sectores_mapa["riesgo_hist"] = (
        CONFIG_MAPA["PESO_MAPA"] * sectores_mapa["riesgo_mapa"]
        + CONFIG_MAPA["PESO_COMUNAL"] * sectores_mapa["riesgo_hist_conaf"]
    ).clip(0, 1)
    sectores_mapa["vulnerabilidad"] = (
        sectores_mapa["comuna_key"].map(VULNERABILIDAD_COMUNA_REF)
        .fillna(CONFIG_MAPA["VULNERABILIDAD_DEFAULT"]).round(2)
    )
    return pd.DataFrame(sectores_mapa.drop(columns="geometry"))[COLUMNAS_SECTORES]


def construir_sectores_desde_igniciones(igniciones_previas):
    """
    Sectores y riesgo a partir de igniciones anteriores a la temporada evaluada: K-means
    sobre los puntos de ignición y riesgo proporcional a las igniciones dentro del radio.
    """
    bbox = CONFIG_MAPA["BBOX_OPERATIVO"]
    previas = igniciones_previas[
        igniciones_previas["lon"].between(bbox[0], bbox[2])
        & igniciones_previas["lat"].between(bbox[1], bbox[3])
    ]
    if len(previas) < CONFIG_MAPA["N_SECTORES"]:
        raise ValueError(
            f"Solo hay {len(previas)} igniciones previas en el área operativa; "
            f"no alcanzan para {CONFIG_MAPA['N_SECTORES']} sectores."
        )

    pts = gpd.GeoSeries(gpd.points_from_xy(previas["lon"], previas["lat"]), crs=4326)
    pts = pts.to_crs(CONFIG_MAPA["CRS_METRICO"])
    X = np.c_[pts.x.values, pts.y.values]
    km = KMeans(n_clusters=CONFIG_MAPA["N_SECTORES"], random_state=CONFIG["SEED"], n_init=20).fit(X)

    radio = CONFIG_MAPA["RADIO_OPERATIVO_M"]
    conteos = np.array([
        int((np.hypot(X[:, 0] - cx, X[:, 1] - cy) <= radio).sum())
        for cx, cy in km.cluster_centers_
    ])
    centros = gpd.GeoSeries(
        gpd.points_from_xy(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1]),
        crs=CONFIG_MAPA["CRS_METRICO"],
    ).to_crs(4326)

    sectores = pd.DataFrame({
        "lat": centros.y.round(4).values,
        "lon": centros.x.round(4).values,
        "n_igniciones_previas": conteos,
        "riesgo_mapa": conteos / max(conteos.max(), 1),
    }).sort_values("riesgo_mapa", ascending=False).reset_index(drop=True)

    sectores["sector_id"] = [f"M{i + 1:02d}" for i in range(len(sectores))]
    sectores["comuna"] = [comuna_mas_cercana(r.lat, r.lon) for r in sectores.itertuples()]
    sectores["comuna_key"] = sectores["comuna"].apply(normalizar_texto).replace(ALIAS_COMUNA)
    sectores["nombre"] = nombrar_sectores(sectores)
    sectores["riesgo_hist_base"] = sectores["riesgo_mapa"]
    # Sin índice comunal: el CSV comunal incluye temporadas posteriores a T0.
    sectores["riesgo_hist"] = sectores["riesgo_mapa"]
    sectores["vulnerabilidad"] = (
        sectores["comuna_key"].map(VULNERABILIDAD_COMUNA_REF)
        .fillna(CONFIG_MAPA["VULNERABILIDAD_DEFAULT"]).round(2)
    )
    for c in COLUMNAS_SECTORES:
        if c not in sectores:
            sectores[c] = np.nan
    return sectores[COLUMNAS_SECTORES + ["n_igniciones_previas"]]


def evaluar_fuga_capas(t0, config):
    """True si las capas de riesgo pueden incluir incendios posteriores a T0."""
    temporadas_capa = config["TEMPORADAS_CAPA_AMENAZA"]
    fin_capa = (
        pd.Timestamp(year=int(temporadas_capa[1][-4:]), month=6, day=30)
        if temporadas_capa else None
    )
    fin_comunal = pd.Timestamp(year=config["ANIO_FIN_RIESGO_COMUNAL"], month=12, day=31)
    return fin_capa is None or t0 <= fin_capa or t0 <= fin_comunal


def construir_sectores(conaf_riesgo_df, config=CONFIG):
    """
    Construye los sectores de monitoreo (o las celdas, si REPRESENTACION = "grilla") según el
    modo de ejecución. Las celdas usan el mapa de amenaza y la densidad de igniciones previas
    (ver grilla.construir_celdas), tanto en operación como en backtest.

    - Backtest con registro de igniciones: riesgo desde igniciones anteriores a la temporada de
      T0; se guardan en ESCENARIO_DIR/<sectores|celdas>_backtest_<temporada>_<huella>.csv.
    - Operación con grilla: celdas en ESCENARIO_DIR/celdas_<huella>.csv.
    - Operación con sectores: sectores desde el mapa de amenaza en ESCENARIO_DIR/sectores.csv.
    Si el archivo existe, se lee desde ahí para no repetir K-means ni geocodificación.
    """
    capa_riesgo = cargar_capa_riesgo(
        MAPA_RIESGO_PATH, CONFIG_MAPA["BBOX_OPERATIVO"],
        CONFIG_MAPA["CRS_METRICO"], CONFIG_MAPA["SCORE_GRID_CODE"],
    )
    igniciones_hist = cargar_igniciones(IGNICIONES_PATH, config)
    usar_congelado = config["USAR_ESCENARIO_CONGELADO"]
    grilla = config.get("REPRESENTACION", "sectores") == "grilla"
    prefijo = "celdas" if grilla else "sectores"
    advertencias = []
    posible_fuga = False

    def huella_de(igniciones):
        """
        Huella de los insumos de las celdas o sectores guardados. Forma parte del nombre del
        archivo, así que un cambio en las igniciones, en los parámetros o en el código de la
        grilla genera un archivo nuevo en vez de reutilizar uno construido con otros insumos.
        """
        h = hashlib.sha1()
        if igniciones is not None:
            h.update(pd.util.hash_pandas_object(
                igniciones[["ignicion_id", "lat", "lon"]], index=False).values.tobytes())
        if grilla:
            import inspect
            from ecoalert import grilla as modulo_grilla
            h.update(inspect.getsource(modulo_grilla).encode())
            h.update(repr(sorted(CONFIG_MAPA.items())).encode())
            h.update(repr([config[k] for k in ("RADIO_DETECCION_M", "CELDAS_POR_PUNTO_CLIMA")]).encode())
        return h.hexdigest()[:8]

    if config["MODO"] == "backtest" and igniciones_hist is not None:
        corte = inicio_temporada(obtener_t0(config))
        temporada = f"{corte.year}-{corte.year + 1}"
        previas = igniciones_hist[igniciones_hist["inicio"] < corte]
        # La huella de las igniciones previas forma parte del nombre: si el registro cambia
        # (por ejemplo, con o sin GOES), los sectores se reconstruyen en vez de reutilizarse.
        huella = huella_de(previas)
        sectores_path = ESCENARIO_DIR / f"{prefijo}_backtest_{temporada}_{huella}.csv"
        if usar_congelado and sectores_path.exists():
            sectores_df = pd.read_csv(sectores_path)
        else:
            if grilla:
                from ecoalert.grilla import construir_celdas
                sectores_df = construir_celdas(capa_riesgo, igniciones_previas=previas, config=config)
            else:
                sectores_df = construir_sectores_desde_igniciones(previas)
            ESCENARIO_DIR.mkdir(parents=True, exist_ok=True)
            sectores_df.to_csv(sectores_path, index=False)
        fuente_riesgo = (
            f"mapa de amenaza SENAPRED 2014-2019 + igniciones anteriores a {corte.date()} "
            f"(temporada evaluada {temporada})" if grilla
            else f"igniciones anteriores a {corte.date()} (temporada evaluada {temporada})"
        )
    elif grilla:
        # Operación con grilla: mapa de amenaza + densidad de todo el registro de igniciones.
        sectores_path = ESCENARIO_DIR / f"{prefijo}_{huella_de(igniciones_hist)}.csv"
        if usar_congelado and sectores_path.exists():
            sectores_df = pd.read_csv(sectores_path)
        else:
            from ecoalert.grilla import construir_celdas
            sectores_df = construir_celdas(capa_riesgo, igniciones_previas=igniciones_hist, config=config)
            if usar_congelado:
                ESCENARIO_DIR.mkdir(parents=True, exist_ok=True)
                sectores_df.to_csv(sectores_path, index=False)
        fuente_riesgo = (
            "mapa de amenaza SENAPRED 2014-2019"
            + (f" + igniciones registradas hasta {igniciones_hist['inicio'].max().date()}"
               if igniciones_hist is not None else "")
        )
    else:
        sectores_path = ESCENARIO_DIR / f"{prefijo}.csv"
        if usar_congelado and sectores_path.exists():
            sectores_df = pd.read_csv(sectores_path)
            fuente_riesgo = f"escenario congelado ({sectores_path.parent.name}/{sectores_path.name})"
        else:
            sectores_df = construir_sectores_desde_mapa(capa_riesgo, conaf_riesgo_df)
            if usar_congelado:
                ESCENARIO_DIR.mkdir(parents=True, exist_ok=True)
                sectores_df.to_csv(sectores_path, index=False)
            fuente_riesgo = "mapa de amenaza SENAPRED/CONAF + índice comunal CONAF 1985-2024"

        if config["MODO"] == "backtest":
            posible_fuga = evaluar_fuga_capas(obtener_t0(config), config)
            if posible_fuga:
                advertencias.append(
                    "Las capas de riesgo y la ubicación de los sectores pueden incluir incendios "
                    "del período evaluado. Con un registro de igniciones en data/igniciones.csv "
                    "se reconstruyen solo con temporadas anteriores."
                )

    return {
        "sectores_df": sectores_df,
        "capa_riesgo": capa_riesgo,
        "igniciones_hist": igniciones_hist,
        "fuente_riesgo": fuente_riesgo,
        "posible_fuga": posible_fuga,
        "advertencias": advertencias,
    }
