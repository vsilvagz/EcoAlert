# Conversión de detecciones satelitales de NASA FIRMS (MODIS y VIIRS) a un registro de
# igniciones con el formato de data/igniciones.csv.
#
# Uso:
#   python -m ecoalert.firms --entrada ../firms --salida data/igniciones.csv
#
# Pasos: lectura de los CSV anuales por país, filtro por tipo y confianza, recorte al área
# operativa, conversión de UTC a hora local y agrupación de detecciones cercanas en espacio y
# tiempo en un mismo incendio. La hora de inicio es la primera detección satelital, que ocurre
# después de la ignición real; la columna deteccion queda vacía porque FIRMS no la registra.

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ecoalert.config import CONFIG, CONFIG_MAPA
from ecoalert.red import distancia_km

# Margen en grados alrededor del área operativa para no cortar incendios que cruzan el borde.
MARGEN_BBOX_GRADOS = 0.05

# Detecciones a menos de esta distancia y de este intervalo se asignan al mismo incendio.
DISTANCIA_AGRUPACION_KM = 1.5
INTERVALO_AGRUPACION_H = 24

# Confianza mínima: VIIRS usa categorías (l, n, h); MODIS usa un porcentaje (0-100).
CONFIANZA_MIN_MODIS = 30


def leer_firms(carpeta):
    """Lee y concatena todos los CSV de FIRMS de la carpeta, con el sensor de cada archivo."""
    tablas = []
    for path in sorted(Path(carpeta).glob("*.csv")):
        df = pd.read_csv(path, dtype={"acq_time": str, "confidence": str})
        df["sensor"] = path.stem.split("_")[0]
        tablas.append(df)
    if not tablas:
        raise FileNotFoundError(f"No hay archivos CSV en {carpeta}")
    return pd.concat(tablas, ignore_index=True)


def filtrar_detecciones(df):
    """Deja detecciones de incendios de vegetación con confianza suficiente dentro del área operativa."""
    # type 0 = incendio de vegetación presunto; 1 = volcán, 2 = fuente térmica fija, 3 = costa afuera.
    df = df[df["type"] == 0].copy()

    es_modis = df["instrument"] == "MODIS"
    conf_modis = pd.to_numeric(df["confidence"].where(es_modis), errors="coerce")
    df = df[(es_modis & (conf_modis >= CONFIANZA_MIN_MODIS)) | (~es_modis & (df["confidence"] != "l"))]

    lon_min, lat_min, lon_max, lat_max = CONFIG_MAPA["BBOX_OPERATIVO"]
    m = MARGEN_BBOX_GRADOS
    return df[
        df["longitude"].between(lon_min - m, lon_max + m)
        & df["latitude"].between(lat_min - m, lat_max + m)
    ].copy()


def hora_local(df, timezone):
    """Convierte acq_date + acq_time (UTC, HHMM) a hora local sin zona horaria."""
    utc = pd.to_datetime(
        df["acq_date"] + " " + df["acq_time"].str.zfill(4), format="%Y-%m-%d %H%M", utc=True
    )
    return utc.dt.tz_convert(timezone).dt.tz_localize(None)


def agrupar_incendios(df):
    """
    Asigna un identificador de incendio por enlace simple: dos detecciones quedan en el mismo
    grupo si están a menos de DISTANCIA_AGRUPACION_KM y a menos de INTERVALO_AGRUPACION_H.
    """
    df = df.sort_values("hora").reset_index(drop=True)
    padre = np.arange(len(df))

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    horas = df["hora"].values
    lat = df["latitude"].values
    lon = df["longitude"].values
    ventana = np.timedelta64(INTERVALO_AGRUPACION_H, "h")

    inicio_ventana = 0
    for i in range(len(df)):
        while horas[i] - horas[inicio_ventana] > ventana:
            inicio_ventana += 1
        if inicio_ventana == i:
            continue
        previos = np.arange(inicio_ventana, i)
        cercanos = previos[distancia_km(lat[previos], lon[previos], lat[i], lon[i]) <= DISTANCIA_AGRUPACION_KM]
        for j in cercanos:
            ri, rj = raiz(i), raiz(j)
            if ri != rj:
                padre[ri] = rj

    df["grupo"] = [raiz(i) for i in range(len(df))]
    return df


def resumir_incendios(df):
    """Una fila por incendio: primera detección como inicio y ubicación media de esa pasada."""
    filas = []
    for _, g in df.groupby("grupo"):
        primera_hora = g["hora"].min()
        primera = g[g["hora"] == primera_hora]
        filas.append({
            "inicio": primera_hora,
            "lat": round(float(primera["latitude"].mean()), 5),
            "lon": round(float(primera["longitude"].mean()), 5),
            "fin_deteccion": g["hora"].max(),
            "n_detecciones": len(g),
            "sensores": ",".join(sorted(g["sensor"].unique())),
            "frp_max": float(g["frp"].max()),
        })
    incendios = pd.DataFrame(filas).sort_values("inicio").reset_index(drop=True)

    # Solo incendios cuya primera detección cae dentro del área operativa.
    lon_min, lat_min, lon_max, lat_max = CONFIG_MAPA["BBOX_OPERATIVO"]
    incendios = incendios[
        incendios["lon"].between(lon_min, lon_max) & incendios["lat"].between(lat_min, lat_max)
    ].reset_index(drop=True)

    incendios.insert(0, "id", [f"F{t:%Y%m%d}-{i + 1:04d}" for i, t in enumerate(incendios["inicio"])])
    incendios["inicio"] = incendios["inicio"].dt.strftime("%Y-%m-%d %H:%M")
    incendios["fin_deteccion"] = incendios["fin_deteccion"].dt.strftime("%Y-%m-%d %H:%M")
    incendios["deteccion"] = ""
    incendios["superficie_ha"] = ""
    incendios["causa"] = ""
    incendios["fuente"] = "NASA FIRMS"
    return incendios[[
        "id", "inicio", "lat", "lon", "deteccion", "superficie_ha", "causa",
        "fin_deteccion", "n_detecciones", "sensores", "frp_max", "fuente",
    ]]


def convertir(carpeta_entrada, salida, timezone=CONFIG["TIMEZONE"]):
    df = leer_firms(carpeta_entrada)
    n_total = len(df)
    df = filtrar_detecciones(df)
    df["hora"] = hora_local(df, timezone)
    incendios = resumir_incendios(agrupar_incendios(df))

    Path(salida).parent.mkdir(parents=True, exist_ok=True)
    incendios.to_csv(salida, index=False)
    print(f"Detecciones leídas: {n_total} | en el área tras filtros: {len(df)} | incendios: {len(incendios)}")
    print(f"Registro escrito en {salida}")
    return incendios


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convierte CSV de NASA FIRMS al formato de data/igniciones.csv.")
    parser.add_argument("--entrada", required=True, help="Carpeta con los CSV anuales de FIRMS")
    parser.add_argument("--salida", default="data/igniciones.csv", help="Archivo CSV de salida")
    args = parser.parse_args()
    convertir(args.entrada, args.salida)
