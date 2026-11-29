"""
Simulación de patrullaje en el período de evaluación (desde CORTE) para comparar dos formas
de representar el territorio con la misma flota, estaciones y modelo de detección:

  - Sectores: 25 puntos ancla (modelo actual). Cada salida va a un sector y vuelve; detecta
    las igniciones a menos de 3 km del punto ancla.
  - Grilla: celdas de 6 km (huella del dron, como Puech et al., 2026). Cada salida recorre
    varias celdas dentro de su autonomía; detecta las igniciones de las celdas que visita.

Política de patrullaje (heurística tipo orienteering, no el MILP de EcoAlert): cada hora, cada
dron disponible sale desde su estación y elige con un criterio greedy los destinos que maximizan
riesgo acumulado por kilómetro adicional, sin superar su distancia útil de ida y vuelta. El
riesgo acumulado de un destino es su riesgo base por las horas desde su última visita (como el
TOP del paper). Tras volar, el dron recarga según la batería consumida.

Supuestos declarados: vuelo las 24 horas (cámara térmica), sin cancelaciones por clima,
probabilidad de detección por visita PROB_DETECCION, humo visible DEMORA_VISIBILIDAD_MIN
después del inicio y ventana de detección VENTANA_DETECCION_H. El inicio de cada ignición
es su primera detección satelital (FIRMS o GOES, la más temprana), cota superior de la
ignición real.

Uso:
    python simulacion_patrullaje.py
Salidas en resultados/cobertura/: simulacion_patrullaje.csv, deteccion_por_flota.png.
"""

import bisect

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from analisis_cobertura import (
    CORTE, LADO_CELDA_M, RADIO_M, SALIDA_DIR, alcance_drones, area_terrestre,
    cargar_igniciones, estaciones_actuales, grilla, riesgo_celdas,
)
from ecoalert.config import CONFIG, CONFIG_MAPA, GOES_DIR
from ecoalert.goes import ajustar_inicio_con_goes, cargar_goes

FIN = pd.Timestamp("2026-01-01")
MULTIPLICADORES_FLOTA = [1, 2, 3, 4]
SEMILLA = CONFIG["SEED"]


def intervalo_wilson(x, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = x / n
    centro = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    radio = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centro - radio, centro + radio


def preparar_flota(hubs, flota, multiplicador):
    """Drones con su estación, distancia útil (m), velocidad (m/h) y consumo (% por m)."""
    est = hubs.set_index("hub_id")
    drones = []
    for m in range(multiplicador):
        for r in flota.itertuples():
            drones.append({
                "id": f"{r.drone_id}-{m + 1}",
                "x": est.at[r.hub_base, "x"], "y": est.at[r.hub_base, "y"],
                "dist_util_m": r.dist_util_km * 1000,
                "vel_m_h": r.velocidad_kmh * 1000,
                "consumo_pct_m": r.consumo_base_por_km * 1.08 / 1000,
                "disponible": 0.25 * len(drones) % 2,  # desfase inicial para no salir todos juntos
            })
    return drones


def simular(nodos_x, nodos_y, riesgo, drones, horas, una_parada):
    """
    Devuelve las visitas por nodo (listas de horas desde el inicio) para la política greedy.
    una_parada=True reproduce el modelo actual: una salida visita un solo nodo y vuelve.
    """
    n = len(nodos_x)
    ultima = np.full(n, -24.0)
    visitas = [[] for _ in range(n)]
    for t in range(horas):
        visitados_hora = np.zeros(n, dtype=bool)
        acumulado = riesgo * (t - ultima)
        for d in drones:
            if d["disponible"] > t:
                continue
            px, py, recorrido = d["x"], d["y"], 0.0
            d_base = np.hypot(nodos_x - d["x"], nodos_y - d["y"])
            while True:
                d_pos = np.hypot(nodos_x - px, nodos_y - py)
                factible = (~visitados_hora) & (recorrido + d_pos + d_base <= d["dist_util_m"]) & (acumulado > 0)
                if not factible.any():
                    break
                puntaje = np.where(factible, acumulado / (d_pos + LADO_CELDA_M), -1.0)
                j = int(puntaje.argmax())
                recorrido += d_pos[j]
                hora_visita = t + recorrido / d["vel_m_h"]
                visitas[j].append(hora_visita)
                visitados_hora[j] = True
                ultima[j] = hora_visita
                acumulado[j] = 0.0
                px, py = nodos_x[j], nodos_y[j]
                if una_parada:
                    break
            if recorrido == 0.0:
                continue
            recorrido += np.hypot(px - d["x"], py - d["y"])
            horas_vuelo = recorrido / d["vel_m_h"]
            horas_carga = recorrido * d["consumo_pct_m"] / CONFIG["CARGA_POR_HORA_DEFAULT"]
            d["disponible"] = t + horas_vuelo + horas_carga
    for v in visitas:
        v.sort()
    return visitas


def evaluar(ign, nodos_de_ign, visitas, alcanzable_nodo, rng):
    """Primera visita válida a algún nodo que cubre la ignición, con la probabilidad de detección."""
    demora = CONFIG["DEMORA_VISIBILIDAD_MIN"] / 60
    ventana = CONFIG["VENTANA_DETECCION_H"]
    filas = []
    for (_, r), nodos in zip(ign.iterrows(), nodos_de_ign):
        s = r["t_h"]
        mejor = np.nan
        for j in nodos:
            v = visitas[j]
            k = bisect.bisect_left(v, s + demora)
            while k < len(v) and v[k] <= s + ventana:
                if rng.random() < CONFIG["PROB_DETECCION"]:
                    mejor = v[k] if np.isnan(mejor) else min(mejor, v[k])
                    break
                k += 1
        filas.append({
            "alcanzable": any(alcanzable_nodo[j] for j in nodos),
            "detectada": not np.isnan(mejor),
            "latencia_min": (mejor - s) * 60 if not np.isnan(mejor) else np.nan,
        })
    return pd.DataFrame(filas)


def main():
    ign = cargar_igniciones()
    tierra = area_terrestre()
    celdas = grilla(tierra, ign)
    previas = ign[ign["conjunto"] == "previas"]
    riesgo_grilla = riesgo_celdas(celdas, previas)

    # Inicio de cada ignición: la detección satelital más temprana (FIRMS o GOES).
    goes = cargar_goes(GOES_DIR, CONFIG["TIMEZONE"], CONFIG["GOES_DIAS_FUENTE_FIJA"])
    ajustado = ajustar_inicio_con_goes(ign.rename(columns={"id": "ignicion_id"}), goes, CONFIG)
    ign["inicio_usado"] = ajustado["inicio"].values
    ev = ign[(ign["inicio_usado"] >= CORTE) & (ign["inicio_usado"] < FIN)].copy()
    ev["t_h"] = (ev["inicio_usado"] - CORTE).dt.total_seconds() / 3600
    horas = int((FIN - CORTE).total_seconds() // 3600) + CONFIG["VENTANA_DETECCION_H"]

    # Sectores del modelo actual (K-means sobre igniciones previas) y su riesgo.
    km = KMeans(n_clusters=CONFIG_MAPA["N_SECTORES"], random_state=SEMILLA, n_init=20)
    km.fit(previas[["x", "y"]].values)
    sx, sy = km.cluster_centers_[:, 0], km.cluster_centers_[:, 1]
    d_prev = np.hypot(previas["x"].values[:, None] - sx[None, :], previas["y"].values[:, None] - sy[None, :])
    riesgo_sect = (d_prev <= RADIO_M).sum(axis=0) + 1e-3
    riesgo_sect = riesgo_sect / riesgo_sect.sum()

    hubs = estaciones_actuales()
    flota = alcance_drones()
    nodos_grilla = [[int(c)] if not np.isnan(c) else [] for c in ev["celda_id"].values]
    d_ev = np.hypot(ev["x"].values[:, None] - sx[None, :], ev["y"].values[:, None] - sy[None, :])
    nodos_sect = [list(np.flatnonzero(fila <= RADIO_M)) for fila in d_ev]

    configuraciones = [
        ("Sectores (actual)", sx, sy, riesgo_sect, nodos_sect, True),
        ("Grilla de 6 km", celdas["cx"].values, celdas["cy"].values, riesgo_grilla, nodos_grilla, False),
    ]
    filas = []
    for nombre, nx, ny, rz, nodos_ign, una in configuraciones:
        for m in MULTIPLICADORES_FLOTA:
            drones = preparar_flota(hubs, flota, m)
            visitas = simular(nx, ny, rz, drones, horas, una)
            alc_nodo = np.zeros(len(nx), dtype=bool)
            for d in drones:
                alc_nodo |= 2 * np.hypot(nx - d["x"], ny - d["y"]) <= d["dist_util_m"]
            res = evaluar(ev, nodos_ign, visitas, alc_nodo, np.random.default_rng(SEMILLA))
            det = int(res["detectada"].sum())
            ic = intervalo_wilson(det, len(res))
            visitas_hora = sum(len(v) for v in visitas) / horas
            filas.append({
                "representacion": nombre, "drones": len(drones), "igniciones": len(res),
                "alcanzables_pct": res["alcanzable"].mean(), "detectadas_pct": det / len(res),
                "ic95_inf": ic[0], "ic95_sup": ic[1],
                "primera_hora_pct": (res["latencia_min"] <= 60).sum() / len(res),
                "latencia_mediana_min": res["latencia_min"].median(),
                "visitas_por_hora": visitas_hora,
            })
            print(f"{nombre:18s} {len(drones):2d} drones: detectadas {det / len(res):.0%} "
                  f"(IC {ic[0]:.0%}-{ic[1]:.0%}), 1.ª hora {filas[-1]['primera_hora_pct']:.0%}, "
                  f"latencia mediana {filas[-1]['latencia_mediana_min']:.0f} min, "
                  f"{visitas_hora:.1f} visitas/h")
    tabla = pd.DataFrame(filas)
    tabla.to_csv(SALIDA_DIR / "simulacion_patrullaje.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    colores = {"Sectores (actual)": "#C0392B", "Grilla de 6 km": "#2E75B6"}
    for nombre, t in tabla.groupby("representacion", sort=False):
        c = colores[nombre]
        ax.plot(t["drones"], t["detectadas_pct"] * 100, "-o", color=c, label=f"{nombre}: detectadas en 6 h")
        ax.fill_between(t["drones"], t["ic95_inf"] * 100, t["ic95_sup"] * 100, color=c, alpha=0.12)
        ax.plot(t["drones"], t["primera_hora_pct"] * 100, "--s", color=c, alpha=0.8,
                label=f"{nombre}: detectadas en la 1.ª hora")
    ax.set_xlabel("Drones (estaciones actuales)")
    ax.set_ylabel("Igniciones (%)")
    ax.set_ylim(0, 100)
    ax.set_xticks(sorted(tabla["drones"].unique()))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title(f"Detección simulada, {CORTE:%m-%Y} a {FIN - pd.Timedelta(days=1):%m-%Y} "
                 f"(n = {len(ev)} igniciones)", fontsize=11)
    fig.tight_layout()
    fig.savefig(SALIDA_DIR / "deteccion_por_flota.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
