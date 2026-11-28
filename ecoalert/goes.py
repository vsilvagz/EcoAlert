# Ajuste de la hora de inicio de las igniciones con detecciones geoestacionarias GOES-East.
#
# FIRMS (VIIRS/MODIS) solo observa en las pasadas del satélite polar (~03:15 y ~15:15 en verano),
# así que su primera detección puede llegar horas después de la ignición. GOES-East observa cada
# 10 minutos (píxel de ~2 km): si detectó el mismo foco antes y sin interrupciones largas hasta la
# detección de FIRMS, su primera detección es una cota superior más ajustada de la ignición.
# Los CSV se generan con descargar_goes.py y se guardan en data/goes/.

from pathlib import Path

import numpy as np
import pandas as pd

from ecoalert.red import distancia_km

COLUMNAS_GOES = ["inicio_firms", "inicio_goes", "lat_goes", "lon_goes", "adelanto_goes_min", "fuente_inicio"]


def cargar_goes(directorio, timezone, min_dias_fuente_fija=None):
    """
    Une los CSV de detecciones GOES de `directorio` y agrega la hora local. None si no hay.
    Si se indica min_dias_fuente_fija, descarta los píxeles detectados en esa cantidad o más de
    días distintos (fuentes térmicas fijas o superficies que se calientan a diario).
    """
    directorio = Path(directorio)
    archivos = sorted(directorio.glob("*.csv")) if directorio.exists() else []
    if not archivos:
        return None
    df = pd.concat([pd.read_csv(a) for a in archivos], ignore_index=True)
    faltan = {"t_ms", "lat", "lon"} - set(df.columns)
    if faltan:
        raise ValueError(f"A los CSV de GOES les faltan columnas: {sorted(faltan)}")
    df = df.drop_duplicates(["t_ms", "lat", "lon"])
    df["hora"] = (
        pd.to_datetime(df["t_ms"], unit="ms", utc=True).dt.tz_convert(timezone).dt.tz_localize(None)
    )
    if min_dias_fuente_fija:
        pixel = [df["lat"].round(3), df["lon"].round(3)]
        dias = df["hora"].dt.date.groupby(pixel).transform("nunique")
        df = df[dias < min_dias_fuente_fija]
    return df.sort_values("hora").reset_index(drop=True)


def ajustar_inicio_con_goes(ign, goes, config):
    """
    Adelanta el `inicio` de cada ignición a la primera detección GOES del mismo foco.

    Para cada ignición se toman los píxeles GOES a menos de GOES_RADIO_KM de su punto, entre
    GOES_VENTANA_PREVIA_H antes y GOES_VENTANA_POSTERIOR_MIN después de su primera detección.
    Desde la detección GOES más cercana a la de FIRMS se retrocede mientras las detecciones
    sean continuas (brechas de a lo más GOES_MAX_BRECHA_H); el punto donde se corta la cadena
    es la primera detección GOES del foco. Si esa cadena ya fue asignada a una ignición
    anterior (el mismo incendio propagándose), la ignición conserva la hora de FIRMS.

    Las igniciones que provienen solo de GOES (columna 'fuente' que empieza con "GOES") ya
    tienen como inicio su primera detección GOES y no se ajustan.

    Agrega las columnas de COLUMNAS_GOES; la ubicación de la ignición no cambia.
    """
    ign = ign.copy()
    solo_goes = ign["fuente"].astype(str).str.startswith("GOES") if "fuente" in ign else pd.Series(False, index=ign.index)
    ign["inicio_firms"] = ign["inicio"].where(~solo_goes)
    ign["inicio_goes"] = pd.NaT
    ign["lat_goes"] = np.nan
    ign["lon_goes"] = np.nan
    ign["adelanto_goes_min"] = np.nan
    ign["fuente_inicio"] = np.where(solo_goes, "GOES (sin FIRMS)", "FIRMS")
    ign.loc[solo_goes, "inicio_goes"] = ign.loc[solo_goes, "inicio"]
    if goes is None or goes.empty or ign.empty:
        return ign

    radio = config["GOES_RADIO_KM"]
    brecha = np.timedelta64(int(config["GOES_MAX_BRECHA_H"] * 60), "m")
    previa = pd.Timedelta(hours=config["GOES_VENTANA_PREVIA_H"])
    posterior = pd.Timedelta(minutes=config["GOES_VENTANA_POSTERIOR_MIN"])

    horas = goes["hora"].values
    lat = goes["lat"].values
    lon = goes["lon"].values
    asignadas = {}

    for i in ign[~solo_goes].sort_values("inicio").index:
        r = ign.loc[i]
        t_ref = pd.Timestamp(r["inicio_firms"])
        idx = np.flatnonzero((horas >= np.datetime64(t_ref - previa)) & (horas <= np.datetime64(t_ref + posterior)))
        if len(idx) == 0:
            continue
        idx = idx[distancia_km(lat[idx], lon[idx], r["lat"], r["lon"]) <= radio]
        if len(idx) == 0:
            continue

        tiempos = np.unique(horas[idx])
        # La cadena debe llegar hasta la detección de FIRMS; si no, es otro incendio anterior.
        if tiempos[-1] < np.datetime64(t_ref) - brecha:
            continue
        j = len(tiempos) - 1
        while j > 0 and tiempos[j] - tiempos[j - 1] <= brecha:
            j -= 1
        t_goes = tiempos[j]

        primeros = idx[horas[idx] == t_goes]
        k = primeros[np.argmin(distancia_km(lat[primeros], lon[primeros], r["lat"], r["lon"]))]
        clave = (t_goes, round(float(lat[k]), 4), round(float(lon[k]), 4))
        adelanto = (pd.Timestamp(r["inicio_firms"]) - pd.Timestamp(t_goes)).total_seconds() / 60

        ign.at[i, "inicio_goes"] = pd.Timestamp(t_goes)
        ign.at[i, "lat_goes"] = float(lat[k])
        ign.at[i, "lon_goes"] = float(lon[k])
        ign.at[i, "adelanto_goes_min"] = adelanto
        if clave in asignadas:
            ign.at[i, "fuente_inicio"] = f"FIRMS (foco GOES ya asignado a {asignadas[clave]})"
        elif adelanto > 0:
            ign.at[i, "inicio"] = pd.Timestamp(t_goes)
            ign.at[i, "fuente_inicio"] = "GOES"
            asignadas[clave] = r["ignicion_id"]
        else:
            ign.at[i, "fuente_inicio"] = "FIRMS (GOES no lo vio antes)"
    return ign


def resumen_goes(ign):
    """Cuántas igniciones adelantó GOES y en cuánto (para el log y la app)."""
    if "fuente_inicio" not in ign:
        return None
    adelantadas = ign[ign["fuente_inicio"] == "GOES"]
    return {
        "igniciones": len(ign),
        "con_goes": int(ign["inicio_goes"].notna().sum()),
        "adelantadas": len(adelantadas),
        "adelanto_mediano_min": float(adelantadas["adelanto_goes_min"].median()) if len(adelantadas) else np.nan,
    }
