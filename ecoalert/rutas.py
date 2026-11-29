# Rutas candidatas para la representación "grilla".
#
# En cada ciclo se generan, para cada dron, recorridos que salen de su estación, pasan por varias
# celdas y vuelven, sin superar su autonomía. El MILP elige a lo más una ruta por dron y hora
# (ver solver.resolver_ecoa_alert_rutas). La generación es greedy, al estilo del orienteering
# (TOP) de Puech et al. (2026): en cada paso se agrega la celda con mayor prioridad por kilómetro
# adicional. Las variantes (largo de la ruta, exponente de la prioridad y primera celda) dan al
# MILP alternativas para repartir la flota y adaptarse a la batería disponible.

import numpy as np

from ecoalert.red import distancia_km

FRACCION_AUTONOMIA = 0.95  # mismo límite de tiempo de vuelo que prioridad.construir_data_k


def _ruta_greedy(valor, d_celdas, d_base, presupuesto_km, lado_km, alfa=1.0, primera=None):
    """Secuencia de celdas (índices) y distancia acumulada al llegar a cada una."""
    n = len(valor)
    en_ruta = np.zeros(n, dtype=bool)
    orden, llegada = [], []
    recorrido = 0.0
    pos = None  # None = estación
    while True:
        d_pos = d_base if pos is None else d_celdas[pos]
        factible = (~en_ruta) & (recorrido + d_pos + d_base <= presupuesto_km)
        if primera is not None and not orden:
            factible = factible & (np.arange(n) == primera)
        if not factible.any():
            break
        puntaje = np.where(factible, valor**alfa / (d_pos + lado_km), -1.0)
        j = int(puntaje.argmax())
        recorrido += d_pos[j]
        orden.append(j)
        llegada.append(recorrido)
        en_ruta[j] = True
        pos = j
    regreso = d_base[pos] if orden else 0.0
    return orden, llegada, recorrido + regreso


def generar_rutas(data, config):
    """
    Devuelve {dron: [ruta, ...]}. Cada ruta es un dict con 'ruta_id', 'celdas' (ids en orden),
    'llegada_km' (distancia recorrida al llegar a cada celda) y 'dist_km' (total, con regreso).
    El valor de cada celda es su prioridad operacional en t = 0.
    """
    sectores = data["sectores_df"].set_index("sector_id").loc[data["G"]]
    hubs = data["hubs_df"].set_index("hub_id")
    lat, lon = sectores["lat"].values, sectores["lon"].values
    d_celdas = distancia_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    lado_km = 2 * config["RADIO_DETECCION_M"] / 1000
    valor = np.array([max(data["w"][(g, 0)], 1e-3) for g in data["G"]])
    n_rutas = config["N_RUTAS_POR_DRON"]

    rutas = {}
    for _, drow in data["drones_df"].iterrows():
        d, h = drow["drone_id"], drow["hub_base"]
        d_base = distancia_km(lat, lon, hubs.at[h, "lat"], hubs.at[h, "lon"])
        autonomia_km = FRACCION_AUTONOMIA * drow["autonomia_min"] / 60 * drow["velocidad_kmh"]

        candidatas = []
        for frac in config["FRACCIONES_RUTA"]:
            presupuesto = frac * autonomia_km
            for alfa in (1.0, 2.0):
                candidatas.append((*_ruta_greedy(valor, d_celdas, d_base, presupuesto, lado_km, alfa), frac))
            alcanzables = np.flatnonzero(2 * d_base <= presupuesto)
            mejores = alcanzables[np.argsort(-valor[alcanzables])][: config["RUTAS_PRIMERA_CELDA"]]
            for j in mejores:
                candidatas.append((*_ruta_greedy(valor, d_celdas, d_base, presupuesto, lado_km, 1.0, primera=j), frac))

        unicas = {}
        for orden, llegada, dist, frac in candidatas:
            if not orden:
                continue
            clave = frozenset(orden)
            if clave not in unicas or dist < unicas[clave][2]:
                unicas[clave] = (orden, llegada, dist, frac)
        # Cupo por largo de ruta, para que siempre haya rutas cortas factibles con poca batería;
        # los cupos que sobran se llenan con las rutas de mayor valor.
        cupo = max(1, n_rutas // len(config["FRACCIONES_RUTA"]))
        por_valor = sorted(unicas.values(), key=lambda r: -valor[r[0]].sum())
        elegidas = []
        for frac in config["FRACCIONES_RUTA"]:
            elegidas += [r for r in por_valor if r[3] == frac][:cupo]
        elegidas += [r for r in por_valor if r not in elegidas][: max(0, n_rutas - len(elegidas))]
        elegidas = sorted(elegidas, key=lambda r: -valor[r[0]].sum())[:n_rutas]
        rutas[d] = [
            {"ruta_id": f"{d}-R{i + 1:02d}", "celdas": [data["G"][j] for j in orden],
             "llegada_km": [float(x) for x in llegada], "dist_km": float(dist)}
            for i, (orden, llegada, dist, _) in enumerate(elegidas)
        ]
    return rutas
