# Simulación por horizonte rodante: en cada ciclo el MILP decide con el pronóstico, el
# simulador aplica la primera decisión con el clima observado y se evalúan las detecciones.

import copy

import pandas as pd

from ecoalert.config import CONFIG, ESCENARIO_DIR
from ecoalert.riesgo import cargar_riesgo_conaf, construir_sectores
from ecoalert.flota import definir_estaciones_carga, definir_flota
from ecoalert.red import construir_nodos, construir_distancias, construir_dist_lookup, crear_estado_inicial
from ecoalert.prioridad import construir_data_k
from ecoalert.politicas import decidir
from ecoalert.igniciones import preparar_igniciones, detectar_igniciones, evaluar_igniciones

# Mismos factores de consumo que construir_data_k.
FACTOR_RESERVA_CONSUMO = 1.08
COEF_VIENTO_CONSUMO = 0.018


def construir_escenario(config=CONFIG):
    conaf_riesgo_df = cargar_riesgo_conaf()
    sectores = construir_sectores(conaf_riesgo_df, config)

    sectores_df, hubs_df = definir_estaciones_carga(sectores["sectores_df"], config=config)
    assert len(hubs_df) == config["N_HUBS"], "Se deben usar 4 estaciones de carga."
    drones_df = definir_flota(hubs_df, config=config)

    ESCENARIO_DIR.mkdir(parents=True, exist_ok=True)
    hubs_df.to_csv(ESCENARIO_DIR / "estaciones.csv", index=False)
    drones_df.to_csv(ESCENARIO_DIR / "drones.csv", index=False)

    nodes_df = construir_nodos(sectores_df, hubs_df)
    dist_df = construir_distancias(nodes_df)

    return {
        "conaf_riesgo_df": conaf_riesgo_df,
        "capa_riesgo": sectores["capa_riesgo"],
        "igniciones_hist": sectores["igniciones_hist"],
        "fuente_riesgo": sectores["fuente_riesgo"],
        "posible_fuga": sectores["posible_fuga"],
        "advertencias": sectores["advertencias"],
        "sectores_df": sectores_df,
        "hubs_df": hubs_df,
        "drones_df": drones_df,
        "nodes_df": nodes_df,
        "dist_df": dist_df,
        "dist_lookup": construir_dist_lookup(dist_df),
    }


def transicion_simulador(data, estado, result, clima_obs_t, config):
    """
    Aplica las acciones de t=0 con el clima observado y devuelve (estado, salidas).

    Cancela las salidas con viento o lluvia observados sobre los umbrales, descuenta la
    batería con el viento observado y reinicia el tiempo sin monitoreo de los sectores visitados.
    """
    nuevo = copy.deepcopy(estado)
    obs = clima_obs_t.set_index("sector_id")
    viento_hub = float(clima_obs_t["viento"].mean())
    precip_hub = float(clima_obs_t["precipitacion"].mean())
    drones_idx = data["drones_df"].set_index("drone_id")
    acciones_por_dron = {a["dron"]: a for a in result["actions"]}
    visitados = set()
    salidas = []

    for d in data["D"]:
        h = data["hub_base"][d]
        tipo = acciones_por_dron.get(d, {"tipo": "espera"})["tipo"]
        bateria = float(estado["bateria"][d])
        ejecutada = tipo

        if tipo == "monitoreo":
            accion = acciones_por_dron[d]
            if "celdas" in accion:
                # Ruta de varias celdas (representación "grilla").
                celdas = accion["celdas"]
                dist_total = accion["dist_km"]
                llegada_km = accion["llegada_km"]
                consumo_plan = accion["energia"]
            else:
                g = accion["sector"]
                celdas = [g]
                dist_total = data["sortie_dist"][(d, g, 0)]
                llegada_km = [dist_total / 2.0]
                consumo_plan = data["energy"][(d, g, 0)]
            viento = max([float(obs.loc[c, "viento"]) for c in celdas] + [viento_hub])
            precip = max([float(obs.loc[c, "precipitacion"]) for c in celdas] + [precip_hub])
            cancelada = viento > config["MAX_WIND_KMH"] or precip > config["MAX_PRECIP_MM"]
            consumo = 0.0
            if cancelada:
                ejecutada = "cancelada_clima"
            else:
                consumo = (
                    float(drones_idx.loc[d, "consumo_base_por_km"]) * dist_total
                    * (1.0 + COEF_VIENTO_CONSUMO * viento) * FACTOR_RESERVA_CONSUMO
                )
                bateria -= consumo
                visitados.update(celdas)
            # Si el consumo real agota la batería, la salida se registra como falla y la batería queda en 0.
            sin_bateria = bateria < 0
            bateria = max(bateria, 0.0)
            viento_pron = max([data["clima_node"][(c, 0)]["viento"] for c in celdas]
                              + [data["clima_node"][(h, 0)]["viento"]])
            velocidad = float(drones_idx.loc[d, "velocidad_kmh"])
            # Una fila por celda visitada, con la hora de paso por esa celda.
            for i, (c, km) in enumerate(zip(celdas, llegada_km)):
                salidas.append({
                    "k": data["k"],
                    "datetime": data["datetime"],
                    "salida_id": f"{data['k']}-{d}",
                    "dron": d,
                    "hub": h,
                    "sector": c,
                    "orden_en_ruta": i + 1,
                    "hora_llegada": data["datetime"] + pd.Timedelta(hours=km / velocidad),
                    "cancelada_clima": cancelada,
                    "viento_pronosticado": viento_pron,
                    "viento_observado": viento,
                    "consumo_plan_pct": consumo_plan,
                    "consumo_real_pct": consumo,
                    "bateria_post_%": bateria,
                    "bajo_minimo": bateria < data["Bmin"][d],
                    "sin_bateria": sin_bateria,
                })
        elif tipo == "carga":
            bateria = min(data["Bmax"][d], bateria + data["rho"][(d, 0)])

        nuevo["hub"][d] = h
        nuevo["pos"][d] = h
        nuevo["bateria"][d] = float(bateria)
        nuevo["accion_previa"][d] = ejecutada

        vuelos = int(estado.get("vuelos_consecutivos", {}).get(d, 0))
        if ejecutada == "monitoreo":
            nuevo["vuelos_consecutivos"][d] = vuelos + 1
        elif ejecutada == "carga":
            nuevo["vuelos_consecutivos"][d] = 0
        else:
            # La espera (o una salida cancelada) reduce el uso consecutivo sin recargar batería.
            nuevo["vuelos_consecutivos"][d] = max(0, vuelos - 1)

    for g in data["G"]:
        nuevo["age"][g] = 0.0 if g in visitados else float(estado["age"][g]) + data["Delta"]

    return nuevo, salidas


def ejecutar_ciclo(k, estado, escenario, clima_df, clima_obs_t, igniciones, detectadas, config):
    """
    Un ciclo del horizonte rodante: decide con el pronóstico según config["POLITICA"], aplica la
    decisión con el clima observado y registra las detecciones en `detectadas`.
    Devuelve (data_k, resultado, estado nuevo, salidas, eventos).
    """
    data_k = construir_data_k(
        k, estado, escenario["sectores_df"], escenario["hubs_df"], escenario["drones_df"],
        escenario["nodes_df"], escenario["dist_df"], clima_df, config, dist_lookup=escenario["dist_lookup"],
    )
    data_k, result = decidir(data_k, estado, config.get("POLITICA", "ecoalert"), config)
    if clima_obs_t is None:
        raise ValueError(f"No hay clima observado para {data_k['datetime']}.")
    estado_nuevo, salidas_k = transicion_simulador(data_k, estado, result, clima_obs_t, config)
    eventos = detectar_igniciones(salidas_k, igniciones, detectadas, config)
    return data_k, result, estado_nuevo, salidas_k, eventos


def simular_horizonte_rodante(config, escenario, clima_df, clima_obs_df, progreso=None):
    """
    Ejecuta K_SIM ciclos horarios. Devuelve snapshots por ciclo, la evaluación de igniciones,
    las salidas ejecutadas y la fuente de las igniciones.
    """
    sectores_df = escenario["sectores_df"]
    drones_df = escenario["drones_df"]
    estado = crear_estado_inicial(drones_df, sectores_df)
    snapshots, salidas_todas, detectadas = [], [], {}

    t0 = pd.Timestamp(clima_df["datetime"].min())
    igniciones, fuente_ign = preparar_igniciones(
        t0, config["K_SIM"], config, escenario["igniciones_hist"],
        escenario["capa_riesgo"], clima_obs_df, sectores_df,
    )
    clima_obs_por_hora = {pd.Timestamp(dt): df for dt, df in clima_obs_df.groupby("datetime")}

    for k in range(config["K_SIM"]):
        estado_pre = copy.deepcopy(estado)
        clima_obs_t = clima_obs_por_hora.get(t0 + pd.Timedelta(hours=k))
        data_k, result, estado, salidas_k, eventos = ejecutar_ciclo(
            k, estado, escenario, clima_df, clima_obs_t, igniciones, detectadas, config,
        )
        estado_post = copy.deepcopy(estado)
        salidas_todas.extend(salidas_k)

        snapshots.append({
            "k": k,
            "datetime": data_k["datetime"],
            "data": data_k,
            "result": result,
            "eventos": eventos,
            "salidas": salidas_k,
            "bateria_plan": {d: float(result["b"][(d, 1)]) for d in data_k["D"]},
            "riesgo_clima_obs": clima_obs_t.set_index("sector_id")["riesgo_climatico"].to_dict(),
            "estado_pre": estado_pre,
            "estado_post": estado_post,
        })

        if progreso is not None:
            progreso(k + 1, config["K_SIM"])

    return {
        "snapshots": snapshots,
        "igniciones_eval_df": evaluar_igniciones(igniciones, detectadas),
        "salidas_df": pd.DataFrame(salidas_todas),
        "fuente_igniciones": fuente_ign,
    }
