# Registro combinado de igniciones: FIRMS sin fuentes térmicas fijas + focos detectados solo por GOES.
#
# Uso: python -m ecoalert.registro
#
# Entradas:
#   data/igniciones_firms.csv   eventos FIRMS (salida de ecoalert.firms), sin modificar.
#   data/goes/*.csv             detecciones GOES-East (salida de descargar_goes.py).
#   data/revision_focos_solo_goes.csv (opcional) decisiones manuales sobre focos solo GOES.
# Salidas:
#   data/igniciones.csv                 registro combinado que lee la simulación.
#   data/fuentes_fijas_descartadas.csv  eventos FIRMS descartados como fuentes fijas.
#   data/revision_focos_solo_goes.csv   focos solo GOES con el criterio automático y una
#                                       columna 'decision_manual' ("si"/"no") que se respeta
#                                       al volver a construir el registro.
#
# Criterios:
#   - Fuente fija FIRMS: celda de FUENTE_FIJA_CELDA_GRADOS con eventos en FUENTE_FIJA_MIN_MESES
#     o más meses distintos del año (refinerías, fundiciones, antorchas: activas todo el año,
#     nocturnas y de FRP bajo). Se conservan los eventos de esas celdas que GOES vio crecer
#     antes que FIRMS, porque son incendios reales cerca de la fuente.
#   - Píxeles GOES persistentes: detectados en GOES_DIAS_FUENTE_FIJA o más días distintos.
#   - Foco GOES: píxeles a menos de GOES_FOCO_RADIO_KM de algún píxel del foco detectado en las
#     GOES_FOCO_BRECHA_H horas anteriores (encadenamiento simple, así un incendio que avanza sigue
#     siendo un mismo foco).
#   - Foco solo GOES: ningún evento FIRMS a menos de GOES_FOCO_RADIO_KM de alguno de sus píxeles
#     que haya estado activo (entre su primera y su última detección) desde GOES_FOCO_VENTANA_FIRMS_H
#     horas antes del inicio del foco hasta esas mismas horas después de su fin, dentro del período
#     que cubre FIRMS. Se incluye si tiene al menos GOES_FOCO_MIN_IMAGENES imágenes con detección.

from pathlib import Path

import numpy as np
import pandas as pd

from ecoalert.config import (
    CONFIG,
    CONFIG_MAPA,
    GOES_DIR,
    IGNICIONES_FIRMS_PATH,
    IGNICIONES_PATH,
)
from ecoalert.goes import ajustar_inicio_con_goes, cargar_goes
from ecoalert.red import distancia_km

DATA_DIR = IGNICIONES_PATH.parent
FUENTES_FIJAS_PATH = DATA_DIR / "fuentes_fijas_descartadas.csv"
REVISION_GOES_PATH = DATA_DIR / "revision_focos_solo_goes.csv"
FUENTE_SOLO_GOES = "GOES-East (sin FIRMS)"


def celdas_fuente_fija(firms, config):
    """Celdas (lat, lon redondeadas) con eventos en muchos meses distintos del año."""
    paso = config["FUENTE_FIJA_CELDA_GRADOS"]
    celda_lat = (firms["lat"] / paso).round().astype(int)
    celda_lon = (firms["lon"] / paso).round().astype(int)
    meses = pd.to_datetime(firms["inicio"]).dt.month
    n_meses = meses.groupby([celda_lat, celda_lon]).transform("nunique")
    return n_meses >= config["FUENTE_FIJA_MIN_MESES"]


def separar_fuentes_fijas(firms, goes, config):
    """Devuelve (eventos FIRMS conservados, eventos descartados como fuente fija)."""
    en_celda_fija = celdas_fuente_fija(firms, config)
    vistos_por_goes = pd.Series(False, index=firms.index)
    if goes is not None:
        ajustado = ajustar_inicio_con_goes(firms.rename(columns={"id": "ignicion_id"}), goes, config)
        vistos_por_goes = (ajustado["fuente_inicio"] == "GOES").values
    descartar = en_celda_fija & ~vistos_por_goes
    return firms[~descartar].copy(), firms[descartar].copy()


def focos_goes(goes, bbox, config):
    """Agrupa los píxeles GOES del área en focos por encadenamiento en espacio y tiempo."""
    g = goes[goes["lon"].between(bbox[0], bbox[2]) & goes["lat"].between(bbox[1], bbox[3])]
    g = g.sort_values("hora").reset_index(drop=True)
    radio = config["GOES_FOCO_RADIO_KM"]
    brecha = pd.Timedelta(hours=config["GOES_FOCO_BRECHA_H"])

    foco = np.full(len(g), -1)
    activos = []  # índices de píxeles recientes por foco: {foco: [índices]}
    ultimo = {}
    for i, r in enumerate(g.itertuples()):
        candidatos = []
        for f in list(ultimo):
            if r.hora - ultimo[f] > brecha:
                del ultimo[f]
                continue
            idx = [j for j in activos[f] if r.hora - g.at[j, "hora"] <= brecha]
            activos[f] = idx
            if idx and (distancia_km(g.loc[idx, "lat"].values, g.loc[idx, "lon"].values, r.lat, r.lon) <= radio).any():
                candidatos.append(f)
        if candidatos:
            f = min(candidatos)
        else:
            f = len(activos)
            activos.append([])
        foco[i] = f
        activos[f].append(i)
        ultimo[f] = r.hora
    g["foco"] = foco
    return g


def resumir_focos(g):
    """Una fila por foco: inicio, fin, ubicación de la primera imagen, imágenes, píxeles y FRP."""
    filas = []
    for f, p in g.groupby("foco"):
        primera = p[p["hora"] == p["hora"].min()]
        filas.append({
            "foco": f,
            "inicio": p["hora"].min(),
            "fin": p["hora"].max(),
            "lat": float(primera["lat"].mean()),
            "lon": float(primera["lon"].mean()),
            "n_imagenes": p["hora"].nunique(),
            "n_pixeles": len(p),
            "frp_max": float(p["Power"].max()),
        })
    return pd.DataFrame(filas)


def marcar_coincidencia_firms(focos, pixeles, firms, config):
    """
    True si algún evento FIRMS activo cerca del foco coincide en el tiempo con él. Un evento
    FIRMS está activo entre su primera y su última detección (fin_deteccion), así que los
    incendios que duran días y que GOES sigue viendo no se cuentan como focos nuevos.
    """
    radio = config["GOES_FOCO_RADIO_KM"]
    ventana = pd.Timedelta(hours=config["GOES_FOCO_VENTANA_FIRMS_H"])
    t_ini = pd.to_datetime(firms["inicio"])
    t_fin = pd.to_datetime(firms["fin_deteccion"]) if "fin_deteccion" in firms else t_ini
    t_fin = t_fin.fillna(t_ini)
    coincide = []
    for f in focos.itertuples():
        en_ventana = firms[(t_ini <= f.fin + ventana) & (t_fin >= f.inicio - ventana)]
        if en_ventana.empty:
            coincide.append(False)
            continue
        p = pixeles[pixeles["foco"] == f.foco]
        cerca = False
        for e in en_ventana.itertuples():
            if (distancia_km(p["lat"].values, p["lon"].values, e.lat, e.lon) <= radio).any():
                cerca = True
                break
        coincide.append(cerca)
    focos = focos.copy()
    focos["coincide_firms"] = coincide
    return focos


def identificadores(focos):
    """Identificador estable por foco: G<fecha>-<hora>, con sufijo si se repite."""
    base = focos["inicio"].dt.strftime("G%Y%m%d-%H%M")
    sufijo = base.groupby(base).cumcount()
    return [b if s == 0 else f"{b}-{s + 1}" for b, s in zip(base, sufijo)]


def revisar_focos_solo_goes(solo, config):
    """Aplica el criterio automático y las decisiones manuales previas, si existen."""
    solo = solo.copy()
    solo["incluir_automatico"] = solo["n_imagenes"] >= config["GOES_FOCO_MIN_IMAGENES"]
    solo["decision_manual"] = ""
    if REVISION_GOES_PATH.exists():
        previa = pd.read_csv(REVISION_GOES_PATH, dtype={"decision_manual": str}).fillna({"decision_manual": ""})
        manual = previa.set_index("id")["decision_manual"].str.strip().str.lower()
        solo["decision_manual"] = solo["id"].map(manual).fillna("")
    decision = solo["decision_manual"].map({"si": True, "sí": True, "no": False})
    solo["incluir"] = decision.where(decision.notna(), solo["incluir_automatico"]).astype(bool)
    return solo


def construir_registro(config=CONFIG):
    if not IGNICIONES_FIRMS_PATH.exists():
        raise FileNotFoundError(
            f"No existe {IGNICIONES_FIRMS_PATH}: es la salida de ecoalert.firms sin modificar."
        )
    firms = pd.read_csv(IGNICIONES_FIRMS_PATH, parse_dates=["inicio"])
    goes = cargar_goes(GOES_DIR, config["TIMEZONE"], config["GOES_DIAS_FUENTE_FIJA"])

    firms_ok, fijas = separar_fuentes_fijas(firms, goes, config)

    solo = pd.DataFrame()
    if goes is not None:
        # Solo el período que cubre FIRMS: fuera de él, "sin FIRMS" significaría "sin datos".
        t_firms = pd.to_datetime(firms["inicio"])
        goes = goes[(goes["hora"] >= t_firms.min().normalize())
                    & (goes["hora"] < t_firms.max().normalize() + pd.Timedelta(days=1))]
        pixeles = focos_goes(goes, CONFIG_MAPA["BBOX_OPERATIVO"], config)
        focos = marcar_coincidencia_firms(resumir_focos(pixeles), pixeles, firms_ok, config)
        solo = focos[~focos["coincide_firms"]].copy()
        solo["id"] = identificadores(solo)
        solo = revisar_focos_solo_goes(solo, config)
        columnas_rev = ["id", "inicio", "fin", "lat", "lon", "n_imagenes", "n_pixeles", "frp_max",
                        "incluir_automatico", "decision_manual", "incluir"]
        solo[columnas_rev].to_csv(REVISION_GOES_PATH, index=False, date_format="%Y-%m-%d %H:%M")
        solo = solo[solo["incluir"]]

    nuevos = pd.DataFrame({
        "id": solo.get("id", pd.Series(dtype=str)),
        "inicio": solo.get("inicio", pd.Series(dtype="datetime64[ns]")),
        "lat": solo.get("lat", pd.Series(dtype=float)).round(5),
        "lon": solo.get("lon", pd.Series(dtype=float)).round(5),
        "fin_deteccion": solo.get("fin", pd.Series(dtype="datetime64[ns]")),
        "n_detecciones": solo.get("n_imagenes", pd.Series(dtype=int)),
        "sensores": "goes",
        "frp_max": solo.get("frp_max", pd.Series(dtype=float)).round(2),
        "fuente": FUENTE_SOLO_GOES,
    })
    for c in ["inicio", "fin_deteccion"]:
        nuevos[c] = pd.to_datetime(nuevos[c]).dt.strftime("%Y-%m-%d %H:%M")
    firms_ok["inicio"] = firms_ok["inicio"].dt.strftime("%Y-%m-%d %H:%M")
    registro = pd.concat([firms_ok, nuevos], ignore_index=True)[firms.columns]
    registro = registro.sort_values("inicio").reset_index(drop=True)
    registro.to_csv(IGNICIONES_PATH, index=False, date_format="%Y-%m-%d %H:%M")
    fijas.to_csv(FUENTES_FIJAS_PATH, index=False, date_format="%Y-%m-%d %H:%M")

    return {
        "firms": len(firms),
        "fuentes_fijas": len(fijas),
        "firms_conservados": len(firms_ok),
        "focos_solo_goes": int(len(solo)) if goes is not None else 0,
        "registro": len(registro),
    }


if __name__ == "__main__":
    resumen = construir_registro()
    print(
        f"FIRMS: {resumen['firms']} eventos, {resumen['fuentes_fijas']} descartados como fuente fija "
        f"→ {resumen['firms_conservados']}.\n"
        f"Focos solo GOES incluidos: {resumen['focos_solo_goes']}.\n"
        f"Registro combinado: {resumen['registro']} igniciones → {IGNICIONES_PATH}"
    )
