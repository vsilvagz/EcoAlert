"""
Análisis de cobertura al estilo de Puech et al. (2026): qué fracción de las igniciones
reales queda al alcance de la flota según cómo se representa el territorio y dónde están
las estaciones de carga.

Configuraciones comparadas (todas con el radio de detección del modelo, 3 km):
  A. Modelo actual: 25 sectores puntuales (K-means sobre igniciones previas); una ignición
     es alcanzable si está a menos de 3 km del punto ancla de algún sector.
  B. Grilla: celdas de 2 × radio (6 km) que cubren el área operativa; un dron recorre
     varias celdas por salida. Una ignición es alcanzable si su celda está dentro del
     alcance de ida y vuelta de algún dron desde su estación. Estaciones actuales.
  C. Grilla con estaciones ubicadas para maximizar el riesgo cubierto (greedy con
     intercambio), con la misma cantidad de estaciones y una curva de 1 a 10 estaciones.

El riesgo para ubicar estaciones y sectores se calcula solo con igniciones anteriores a
CORTE; la evaluación usa las igniciones desde CORTE (fuera de muestra en el tiempo).

Además estima la capacidad de la flota en la grilla: celdas que recorre por hora y cada
cuánto puede volver a cada celda alcanzable, frente a la ventana de detección.

Uso:
    python analisis_cobertura.py
Salidas en resultados/cobertura/: resumen.csv, curva_estaciones.csv, estaciones_optimas.csv,
mapa_cobertura.png y curva_estaciones.png.
"""

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import box
from sklearn.cluster import KMeans

from ecoalert.config import BASE_DIR, CONFIG, CONFIG_MAPA, IGNICIONES_PATH, MAPA_RIESGO_PATH
from ecoalert.flota import ESTACIONES_FIJAS, definir_flota

CORTE = pd.Timestamp("2023-07-01")          # inicio de la temporada 2023-2024
RADIO_M = CONFIG["RADIO_DETECCION_M"]       # 3.000 m, coherente con el paper (2,9 km)
LADO_CELDA_M = 2 * RADIO_M                  # huella del dron: cuadrado de lado 2r (como el paper)
FACTOR_RESERVA = 1.08                       # mismo factor de consumo que prioridad.py
FRACCION_TIEMPO = 0.95                      # mismo límite de autonomía que prioridad.py
MAX_ESTACIONES_CURVA = 10
SALIDA_DIR = BASE_DIR / "resultados" / "cobertura"
CRS = CONFIG_MAPA["CRS_METRICO"]


# ----------------------------------------------------------------------------------------
# Datos
# ----------------------------------------------------------------------------------------

def cargar_igniciones():
    ign = pd.read_csv(IGNICIONES_PATH, parse_dates=["inicio"])
    lon0, lat0, lon1, lat1 = CONFIG_MAPA["BBOX_OPERATIVO"]
    ign = ign[ign["lon"].between(lon0, lon1) & ign["lat"].between(lat0, lat1)].copy()
    pts = gpd.GeoSeries(gpd.points_from_xy(ign["lon"], ign["lat"]), crs=4326).to_crs(CRS)
    ign["x"], ign["y"] = pts.x.values, pts.y.values
    ign["conjunto"] = np.where(ign["inicio"] < CORTE, "previas", "evaluacion")
    return ign.reset_index(drop=True)


def area_terrestre():
    """Unión de los polígonos de amenaza CONAF/SENAPRED en el área operativa (aproxima tierra)."""
    lon0, lat0, lon1, lat1 = CONFIG_MAPA["BBOX_OPERATIVO"]
    capa = gpd.read_file(MAPA_RIESGO_PATH, bbox=(lon0 - 0.1, lat0 - 0.1, lon1 + 0.1, lat1 + 0.1))
    return capa.to_crs(CRS).geometry.union_all()


def grilla(tierra, ign):
    """Celdas de LADO_CELDA_M sobre el área operativa que tocan tierra o contienen igniciones."""
    lon0, lat0, lon1, lat1 = CONFIG_MAPA["BBOX_OPERATIVO"]
    marco = gpd.GeoSeries([box(lon0, lat0, lon1, lat1)], crs=4326).to_crs(CRS).total_bounds
    xs = np.arange(marco[0], marco[2], LADO_CELDA_M)
    ys = np.arange(marco[1], marco[3], LADO_CELDA_M)
    celdas = gpd.GeoDataFrame(
        {"cx": [x + LADO_CELDA_M / 2 for y in ys for x in xs],
         "cy": [y + LADO_CELDA_M / 2 for y in ys for x in xs]},
        geometry=[box(x, y, x + LADO_CELDA_M, y + LADO_CELDA_M) for y in ys for x in xs],
        crs=CRS,
    )
    celdas["frac_tierra"] = celdas.geometry.intersection(tierra).area / LADO_CELDA_M**2
    celdas["col"] = ((celdas["cx"] - marco[0]) // LADO_CELDA_M).astype(int)
    celdas["fila"] = ((celdas["cy"] - marco[1]) // LADO_CELDA_M).astype(int)
    ign["col"] = ((ign["x"] - marco[0]) // LADO_CELDA_M).astype(int)
    ign["fila"] = ((ign["y"] - marco[1]) // LADO_CELDA_M).astype(int)
    con_ign = set(zip(ign["col"], ign["fila"]))
    celdas["con_igniciones"] = [(c, f) in con_ign for c, f in zip(celdas["col"], celdas["fila"])]
    celdas = celdas[(celdas["frac_tierra"] > 0.05) | celdas["con_igniciones"]].reset_index(drop=True)
    celdas["celda_id"] = np.arange(len(celdas))
    ign["celda_id"] = ign.merge(celdas[["col", "fila", "celda_id"]], on=["col", "fila"], how="left")["celda_id"].values
    return celdas


def riesgo_celdas(celdas, previas):
    """Riesgo por celda: densidad suavizada (kernel gaussiano de 1 celda) de igniciones previas."""
    dx = celdas["cx"].values[:, None] - previas["x"].values[None, :]
    dy = celdas["cy"].values[:, None] - previas["y"].values[None, :]
    dens = np.exp(-(dx**2 + dy**2) / (2 * LADO_CELDA_M**2)).sum(axis=1)
    return dens / dens.sum()


# ----------------------------------------------------------------------------------------
# Flota y estaciones
# ----------------------------------------------------------------------------------------

def alcance_drones():
    """Distancia útil por salida (km) de cada dron: batería sobre la reserva y autonomía."""
    hubs = pd.DataFrame(ESTACIONES_FIJAS)
    flota = definir_flota(hubs).copy()
    bateria_util = 100 - CONFIG["BATERIA_RESERVA_POST_MISION"]
    por_bateria = bateria_util / (flota["consumo_base_por_km"] * FACTOR_RESERVA)
    por_tiempo = FRACCION_TIEMPO * flota["autonomia_min"] / 60 * flota["velocidad_kmh"]
    flota["dist_util_km"] = np.minimum(por_bateria, por_tiempo)
    flota["radio_km"] = flota["dist_util_km"] / 2
    flota["min_vuelo"] = 60 * flota["dist_util_km"] / flota["velocidad_kmh"]
    flota["consumo_pct"] = flota["dist_util_km"] * flota["consumo_base_por_km"] * FACTOR_RESERVA
    flota["h_recarga"] = flota["consumo_pct"] / CONFIG["CARGA_POR_HORA_DEFAULT"]
    flota["h_ciclo"] = flota["min_vuelo"] / 60 + flota["h_recarga"]
    flota["celdas_por_salida"] = flota["dist_util_km"] * 1000 / LADO_CELDA_M
    flota["celdas_por_hora"] = flota["celdas_por_salida"] / flota["h_ciclo"]
    return flota


def estaciones_actuales():
    hubs = pd.DataFrame(ESTACIONES_FIJAS)
    pts = gpd.GeoSeries(gpd.points_from_xy(hubs["lon"], hubs["lat"]), crs=4326).to_crs(CRS)
    hubs["x"], hubs["y"] = pts.x.values, pts.y.values
    return hubs


def cobertura_estaciones(celdas, ex, ey, radio_m):
    """Matriz booleana celdas × estaciones: la celda está dentro del alcance de ida y vuelta."""
    d = np.hypot(celdas["cx"].values[:, None] - np.asarray(ex)[None, :],
                 celdas["cy"].values[:, None] - np.asarray(ey)[None, :])
    return d <= np.asarray(radio_m)[None, :]


def ubicar_estaciones(celdas, riesgo, k, radio_m):
    """
    Elige k celdas candidatas (sus centros) para estaciones maximizando el riesgo cubierto:
    selección greedy y luego intercambios de a una estación mientras mejore.
    """
    cubre = cobertura_estaciones(celdas, celdas["cx"].values, celdas["cy"].values,
                                 np.full(len(celdas), radio_m))
    valor = lambda sel: riesgo[cubre[:, sel].any(axis=1)].sum() if sel else 0.0
    sel = []
    for _ in range(k):
        mejor = max((c for c in range(len(celdas)) if c not in sel), key=lambda c: valor(sel + [c]))
        sel.append(mejor)
    mejora = True
    while mejora:
        mejora = False
        for i in range(len(sel)):
            for c in range(len(celdas)):
                if c in sel:
                    continue
                prueba = sel[:i] + [c] + sel[i + 1:]
                if valor(prueba) > valor(sel) + 1e-12:
                    sel, mejora = prueba, True
    return sel


# ----------------------------------------------------------------------------------------
# Evaluación
# ----------------------------------------------------------------------------------------

def alcanzables_grilla(ign_eval, celdas_cubiertas):
    return ign_eval["celda_id"].isin(celdas_cubiertas)


def main():
    SALIDA_DIR.mkdir(parents=True, exist_ok=True)
    ign = cargar_igniciones()
    previas, evaluacion = ign[ign["conjunto"] == "previas"], ign[ign["conjunto"] == "evaluacion"]
    tierra = area_terrestre()
    celdas = grilla(tierra, ign)
    previas, evaluacion = ign[ign["conjunto"] == "previas"], ign[ign["conjunto"] == "evaluacion"]
    riesgo = riesgo_celdas(celdas, previas)
    celdas["riesgo"] = riesgo
    flota = alcance_drones()
    hubs = estaciones_actuales()

    # A. Modelo actual: 25 sectores K-means sobre igniciones previas, radio 3 km.
    km = KMeans(n_clusters=CONFIG_MAPA["N_SECTORES"], random_state=CONFIG["SEED"], n_init=20)
    km.fit(previas[["x", "y"]].values)
    sx, sy = km.cluster_centers_[:, 0], km.cluster_centers_[:, 1]
    d_sector = np.hypot(evaluacion["x"].values[:, None] - sx[None, :],
                        evaluacion["y"].values[:, None] - sy[None, :])
    alc_a = (d_sector <= RADIO_M).any(axis=1)

    # B. Grilla con estaciones actuales: alcance real de los drones de cada estación.
    radio_hub = flota.groupby("hub_base")["radio_km"].max().reindex(hubs["hub_id"]).values * 1000
    cubre_b = cobertura_estaciones(celdas, hubs["x"], hubs["y"], radio_hub).any(axis=1)
    alc_b = alcanzables_grilla(evaluacion, celdas.loc[cubre_b, "celda_id"])

    # C. Grilla con estaciones optimizadas (alcance medio de la flota) y curva 1..10.
    radio_medio = flota["radio_km"].mean() * 1000
    cubre_b_medio = cobertura_estaciones(celdas, hubs["x"], hubs["y"],
                                         np.full(len(hubs), radio_medio)).any(axis=1)
    alc_b_medio = alcanzables_grilla(evaluacion, celdas.loc[cubre_b_medio, "celda_id"])
    curva, optimas = [], {}
    for k in range(1, MAX_ESTACIONES_CURVA + 1):
        sel = ubicar_estaciones(celdas, riesgo, k, radio_medio)
        cubre = cobertura_estaciones(celdas, celdas.loc[sel, "cx"], celdas.loc[sel, "cy"],
                                     np.full(k, radio_medio)).any(axis=1)
        alc = alcanzables_grilla(evaluacion, celdas.loc[cubre, "celda_id"])
        curva.append({"estaciones": k, "pct_alcanzables": alc.mean(), "celdas_cubiertas": int(cubre.sum()),
                      "km2_cubiertos": cubre.sum() * LADO_CELDA_M**2 / 1e6, "riesgo_previo_cubierto": riesgo[cubre].sum()})
        optimas[k] = (sel, cubre, alc)
    curva = pd.DataFrame(curva)
    k_actual = len(hubs)
    sel_c, cubre_c, alc_c = optimas[k_actual]

    # Capacidad de la flota en la grilla.
    celdas_hora = flota["celdas_por_hora"].sum()
    def revisita(n_celdas):
        return n_celdas / celdas_hora

    area_sectores = gpd.GeoSeries(gpd.points_from_xy(sx, sy), crs=CRS).buffer(RADIO_M).union_all().area / 1e6
    n_eval = len(evaluacion)
    resumen = pd.DataFrame([
        {"configuracion": "A. 25 sectores puntuales (modelo actual)", "estaciones": k_actual,
         "pct_alcanzables": alc_a.mean(), "n_alcanzables": int(alc_a.sum()), "km2_cubiertos": area_sectores,
         "celdas_alcanzables": np.nan, "revisita_h": np.nan},
        {"configuracion": "B. Grilla, estaciones actuales", "estaciones": k_actual,
         "pct_alcanzables": alc_b.mean(), "n_alcanzables": int(alc_b.sum()),
         "km2_cubiertos": cubre_b.sum() * LADO_CELDA_M**2 / 1e6,
         "celdas_alcanzables": int(cubre_b.sum()), "revisita_h": revisita(cubre_b.sum())},
        {"configuracion": "C. Grilla, estaciones optimizadas", "estaciones": k_actual,
         "pct_alcanzables": alc_c.mean(), "n_alcanzables": int(alc_c.sum()),
         "km2_cubiertos": cubre_c.sum() * LADO_CELDA_M**2 / 1e6,
         "celdas_alcanzables": int(cubre_c.sum()), "revisita_h": revisita(cubre_c.sum())},
    ])
    resumen["n_evaluacion"] = n_eval
    area_total = len(celdas) * LADO_CELDA_M**2 / 1e6

    resumen.to_csv(SALIDA_DIR / "resumen.csv", index=False)
    curva.to_csv(SALIDA_DIR / "curva_estaciones.csv", index=False)
    opt = celdas.loc[sel_c, ["cx", "cy"]]
    opt_ll = gpd.GeoSeries(gpd.points_from_xy(opt["cx"], opt["cy"]), crs=CRS).to_crs(4326)
    pd.DataFrame({"estacion": [f"E{i + 1}" for i in range(len(sel_c))],
                  "lat": opt_ll.y.round(5).values, "lon": opt_ll.x.round(5).values}).to_csv(
        SALIDA_DIR / "estaciones_optimas.csv", index=False)
    flota[["drone_id", "tipo", "hub_base", "dist_util_km", "radio_km", "min_vuelo", "h_recarga",
           "h_ciclo", "celdas_por_salida", "celdas_por_hora"]].round(2).to_csv(
        SALIDA_DIR / "capacidad_flota.csv", index=False)

    # ------------------------------------------------------------------------------------
    # Figuras
    # ------------------------------------------------------------------------------------
    tierra_gs = gpd.GeoSeries([tierra], crs=CRS)
    fig, ejes = plt.subplots(1, 3, figsize=(18, 7.2), sharex=True, sharey=True)
    paneles = [
        ("A. 25 sectores puntuales (actual)", None, alc_a, hubs[["x", "y"]].values),
        ("B. Grilla de 6 km, estaciones actuales", cubre_b, alc_b.values, hubs[["x", "y"]].values),
        (f"C. Grilla de 6 km, {k_actual} estaciones optimizadas", cubre_c, alc_c.values,
         celdas.loc[sel_c, ["cx", "cy"]].values),
    ]
    for ax, (titulo, cubre, alc, est) in zip(ejes, paneles):
        tierra_gs.plot(ax=ax, color="#ECEAE4", edgecolor="none")
        if cubre is None:
            gpd.GeoSeries(gpd.points_from_xy(sx, sy), crs=CRS).buffer(RADIO_M).plot(
                ax=ax, color="#9DC3E6", alpha=0.6, edgecolor="#2E75B6", linewidth=0.6)
        else:
            celdas[~cubre].boundary.plot(ax=ax, color="#C9C6BE", linewidth=0.3)
            celdas[cubre].plot(ax=ax, color="#9DC3E6", alpha=0.6, edgecolor="#2E75B6", linewidth=0.4)
        ax.scatter(evaluacion["x"][~alc], evaluacion["y"][~alc], s=10, c="#C0392B", label="Fuera de alcance", zorder=3)
        ax.scatter(evaluacion["x"][alc], evaluacion["y"][alc], s=10, c="#1E8449", label="Alcanzable", zorder=3)
        ax.scatter(est[:, 0], est[:, 1], marker="^", s=90, c="#1F2A44", edgecolor="white", label="Estación", zorder=4)
        ax.set_title(f"{titulo}\n{alc.mean():.1%} de las igniciones alcanzables", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    ejes[0].legend(loc="lower left", fontsize=8, frameon=True)
    fig.text(0.5, 0.01, "Fondo gris: zonas con amenaza de incendio (CONAF/SENAPRED). Celdas azules: dentro del "
             "alcance de ida y vuelta de los drones.", ha="center", fontsize=9, color="#555555")
    fig.suptitle(f"Igniciones de evaluación ({CORTE:%d-%m-%Y} en adelante, n = {n_eval}) al alcance de la flota",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(SALIDA_DIR / "mapa_cobertura.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(curva["estaciones"], curva["pct_alcanzables"] * 100, "-o", color="#2E75B6",
            label="Grilla, estaciones optimizadas")
    ax.axhline(alc_a.mean() * 100, color="#C0392B", ls="--", lw=1.2,
               label=f"Modelo actual (25 sectores): {alc_a.mean():.0%}")
    ax.scatter([k_actual], [alc_b_medio.mean() * 100], marker="s", color="#1F2A44", zorder=3,
               label=f"Grilla, {k_actual} estaciones actuales (mismo alcance): {alc_b_medio.mean():.0%}")
    ax.set_xlabel("Número de estaciones de carga")
    ax.set_ylabel("Igniciones alcanzables (%)")
    ax.set_ylim(0, 100)
    ax.set_xticks(curva["estaciones"])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Cobertura de igniciones fuera de muestra según número de estaciones\n"
                 f"(cada estación con el alcance medio de la flota: {radio_medio / 1000:.0f} km de radio)", fontsize=10)
    fig.tight_layout()
    fig.savefig(SALIDA_DIR / "curva_estaciones.png", dpi=150)
    plt.close(fig)

    print(f"Igniciones: {len(previas)} previas (riesgo y ubicación), {n_eval} de evaluación.")
    print(f"Grilla: {len(celdas)} celdas de {LADO_CELDA_M / 1000:.0f} km ({area_total:.0f} km²).")
    print(resumen.round(3).to_string(index=False))
    print(curva.round(3).to_string(index=False))
    print(f"Flota: {celdas_hora:.1f} celdas por hora; radio medio {radio_medio / 1000:.1f} km.")
    print(f"Grilla con radio medio y estaciones actuales: {alc_b_medio.mean():.1%}")


if __name__ == "__main__":
    main()
