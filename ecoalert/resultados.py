# Tablas de resultados, métricas de proceso y de resultado, y exportación a CSV.

import os
import pickle

import numpy as np
import pandas as pd

from ecoalert.config import CONFIG


def construir_tablas_resultados(snapshots):
    acciones_rows, drones_rows, sectores_rows, eventos_rows = [], [], [], []

    for snap in snapshots:
        k, dt, data, result, estado_post = snap["k"], snap["datetime"], snap["data"], snap["result"], snap["estado_post"]

        for a in result["actions"]:
            acciones_rows.append({
                "k": k,
                "datetime": dt,
                "dron": a["dron"],
                "accion": a["tipo"],
                "accion_ejecutada": estado_post["accion_previa"][a["dron"]],
                "desde": a["desde"],
                "sector": a["sector"],
                "celdas_ruta": ", ".join(a["celdas"]) if a.get("celdas") else None,
                "retorno": a["retorno"],
                "carga_en": a["carga_en"],
                "bateria_plan_%": snap.get("bateria_plan", {}).get(a["dron"], np.nan),
                "bateria_post_%": estado_post["bateria"][a["dron"]],
            })

        for d in data["D"]:
            drones_rows.append({
                "k": k,
                "datetime": dt,
                "dron": d,
                "hub_base": data["hub_base"][d],
                "bateria_%": estado_post["bateria"][d]
            })

        for g in data["G"]:
            comps = data.get("priority_components", {}).get((g, 0), {})
            clima_g = data["clima_node"][(g, 0)]
            sectores_rows.append({
                "k": k,
                "datetime": dt,
                "sector": g,
                "age_pre_min": data["age0"][g],
                "age_post_min": estado_post["age"][g],
                "sla_min": data["L"][g],
                "monitoreado": result["y"][(g, 0)] > 0.5,
                "prioridad": data["w"][(g, 0)],
                "prioritario": data["critical"][(g, 0)] == 1,
                "urgente_operacional": data.get("urgent", {}).get((g, 0), 0) == 1,
                "drones_factibles": data.get("coverage_count", {}).get((g, 0), np.nan),
                "riesgo_hist": comps.get("riesgo_hist", np.nan),
                "riesgo_climatico": comps.get("riesgo_climatico", clima_g["riesgo_climatico"]),
                "age_norm": comps.get("age_norm", np.nan),
                "vulnerabilidad": comps.get("vulnerabilidad", np.nan),
                "comp_hist": comps.get("comp_hist", np.nan),
                "comp_clima": comps.get("comp_clima", np.nan),
                "comp_age": comps.get("comp_age", np.nan),
                "comp_vuln": comps.get("comp_vuln", np.nan),
                "abandono_boost": comps.get("abandono_boost", np.nan),
                "penalizacion_reciente": comps.get("penalizacion_reciente", np.nan),
                "miss_urgent": result.get("miss_urgent", {}).get((g, 0), np.nan),
                "temperatura": clima_g["temperatura"],
                "humedad": clima_g["humedad"],
                "viento": clima_g["viento"],
                "precipitacion": clima_g["precipitacion"],
            })

        for ev in snap["eventos"]:
            eventos_rows.append({"k": k, "datetime": dt, **ev})

    return (
        pd.DataFrame(acciones_rows),
        pd.DataFrame(drones_rows),
        pd.DataFrame(sectores_rows),
        pd.DataFrame(eventos_rows),
    )


def calcular_metricas(snapshots):
    rows = []
    for snap in snapshots:
        k, dt, data, result, estado_post = snap["k"], snap["datetime"], snap["data"], snap["result"], snap["estado_post"]
        D, G = data["D"], data["G"]
        acciones = result["actions"]

        # Sectores visitados por salidas que el simulador ejecutó (no las planificadas).
        salidas_snap = snap.get("salidas", [])
        monitoreados = sorted({s["sector"] for s in salidas_snap if not s["cancelada_clima"]})
        prioritarios = [g for g in G if data["w"][(g, 0)] >= data["priority_threshold"]]
        prioritarios_mon = [g for g in monitoreados if g in prioritarios]

        total_priority_mass = sum(data["w"][(g, 0)] for g in prioritarios)
        monitored_priority_mass = sum(data["w"][(g, 0)] for g in prioritarios_mon)
        cobertura_prioritaria = monitored_priority_mass / total_priority_mass if total_priority_mass > 0 else 1.0

        vuelos = sum(1 for a in acciones if a["tipo"] == "monitoreo")
        cargas = sum(1 for a in acciones if a["tipo"] == "carga")
        esperas = sum(1 for a in acciones if a["tipo"] == "espera")

        distancia_total = 0.0
        consumo_total = 0.0
        for a in acciones:
            if a["tipo"] == "monitoreo":
                d, g = a["dron"], a["sector"]
                distancia_total += a["dist_km"] if "dist_km" in a else data["sortie_dist"][(d, g, 0)]
                consumo_total += a["energia"] if "energia" in a else data["energy"][(d, g, 0)]

        bat_vals = [estado_post["bateria"][d] for d in D]
        age_vals = [estado_post["age"][g] for g in G]
        sectores_sobre_sla = [g for g in G if estado_post["age"][g] > data["L"][g]]
        pendientes_criticos = [g for g in prioritarios if g not in prioritarios_mon]

        rows.append({
            "k": k,
            "datetime": dt,
            "cobertura_prioritaria": cobertura_prioritaria,
            "prioritarios_total": len(prioritarios),
            "prioritarios_monitoreados": len(prioritarios_mon),
            "pendientes_criticos": len(pendientes_criticos),
            "sectores_sobre_SLA": len(sectores_sobre_sla),
            "sectores_monitoreados": len(monitoreados),
            "vuelos": vuelos,
            "cargas": cargas,
            "esperas": esperas,
            "bateria_promedio": np.mean(bat_vals),
            "bateria_minima": np.min(bat_vals),
            "age_promedio": np.mean(age_vals),
            "age_maximo": np.max(age_vals),
            "distancia_total_km": distancia_total,
            "consumo_estimado_pct": consumo_total,
            "drones_sobre_70": sum(1 for v in bat_vals if v >= 70),
            "drones_bajo_45": sum(1 for v in bat_vals if v < 45),
            "eventos": len(snap["eventos"])
        })

        # Cobertura de referencia, independiente de los pesos de prioridad:
        # riesgo_ref = 0,5·riesgo histórico + 0,5·riesgo climático observado.
        riesgo_obs = snap.get("riesgo_clima_obs", {})
        riesgo_ref = {
            g: 0.5 * data["priority_components"][(g, 0)]["riesgo_hist"]
               + 0.5 * riesgo_obs.get(g, data["priority_components"][(g, 0)]["riesgo_climatico"])
            for g in G
        }
        total_ref = sum(riesgo_ref.values())
        rows[-1].update({
            "cobertura_riesgo_ref": sum(riesgo_ref[g] for g in monitoreados) / total_ref if total_ref > 0 else np.nan,
            # Con rutas, una salida tiene una fila por celda: se cuentan salidas, no filas.
            "vuelos_cancelados_clima": len({(s["dron"], s["k"]) for s in salidas_snap if s["cancelada_clima"]}),
            "drones_bajo_bateria_min": sum(1 for d in D if estado_post["bateria"][d] < data["Bmin"][d]),
            "salidas_sin_bateria": len({(s["dron"], s["k"]) for s in salidas_snap if s.get("sin_bateria")}),
            "error_bateria_max_pct": (
                max(abs(estado_post["bateria"][d] - snap["bateria_plan"][d]) for d in D)
                if "bateria_plan" in snap else np.nan
            ),
            "detecciones": len(snap["eventos"]),
            "solver_s": result.get("runtime_s", np.nan),
        })
    return pd.DataFrame(rows)


def intervalo_wilson(x, n, z=1.96):
    """Intervalo de confianza de Wilson para una proporción x/n."""
    if n == 0:
        return (np.nan, np.nan)
    p = x / n
    centro = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    radio = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return (centro - radio, centro + radio)


def calcular_metricas_resultado(igniciones_eval_df, fuente_igniciones, posible_fuga):
    """
    Métricas sobre igniciones con ventana de detección completa: alcanzabilidad, tasa de
    detección con IC 95 %, latencia y anticipación frente a la hora de detección registrada.
    """
    ev = igniciones_eval_df[igniciones_eval_df["ventana_completa"].astype(bool)]
    n = len(ev)
    det = ev[ev["detectada"]]
    ic = intervalo_wilson(len(det), n)
    con_conaf = det["anticipacion_conaf_min"].dropna()
    sup = pd.to_numeric(ev["superficie_ha"], errors="coerce")
    return pd.DataFrame([{
        "fuente_igniciones": fuente_igniciones,
        "igniciones_evaluadas": n,
        "igniciones_censuradas": int((~igniciones_eval_df["ventana_completa"].astype(bool)).sum()),
        "alcanzabilidad": ev["alcanzable"].mean() if n else np.nan,
        "tasa_deteccion": len(det) / n if n else np.nan,
        "ic95_inf": ic[0],
        "ic95_sup": ic[1],
        "deteccion_primera_hora": (det["latencia_min"] <= 60).sum() / n if n else np.nan,
        "latencia_mediana_min": det["latencia_min"].median() if len(det) else np.nan,
        "latencia_p90_min": det["latencia_min"].quantile(0.9) if len(det) else np.nan,
        "pct_antes_que_conaf": (con_conaf > 0).mean() if len(con_conaf) else np.nan,
        "anticipacion_mediana_min": con_conaf.median() if len(con_conaf) else np.nan,
        "deteccion_ponderada_superficie": (
            sup[ev["detectada"]].sum() / sup.sum() if sup.notna().any() and sup.sum() > 0 else np.nan
        ),
        "posible_fuga_capas": posible_fuga,
    }])


def consolidar_resultados(salida_sim, escenario, clima_df, clima_obs_df, fuente_clima, config):
    snapshots = salida_sim["snapshots"]
    acciones_df, drones_estado_df, sectores_estado_df, eventos_df = construir_tablas_resultados(snapshots)
    metricas_df = calcular_metricas(snapshots)
    metricas_resultado_df = calcular_metricas_resultado(
        salida_sim["igniciones_eval_df"], salida_sim["fuente_igniciones"], escenario["posible_fuga"]
    )

    return {
        "config": config,
        "snapshots": snapshots,
        "clima_df": clima_df,
        "clima_obs_df": clima_obs_df,
        "fuente_clima": fuente_clima,
        "fuente_riesgo": escenario["fuente_riesgo"],
        "fuente_igniciones": salida_sim["fuente_igniciones"],
        "posible_fuga": escenario["posible_fuga"],
        "advertencias": escenario["advertencias"],
        "igniciones_eval_df": salida_sim["igniciones_eval_df"],
        "salidas_df": salida_sim["salidas_df"],
        "metricas_resultado_df": metricas_resultado_df,
        "sectores_df": escenario["sectores_df"],
        "hubs_df": escenario["hubs_df"],
        "drones_df": escenario["drones_df"],
        "conaf_riesgo_df": escenario["conaf_riesgo_df"],
        "acciones_df": acciones_df,
        "drones_estado_df": drones_estado_df,
        "sectores_estado_df": sectores_estado_df,
        "eventos_df": eventos_df,
        "metricas_df": metricas_df,
    }


def exportar_resultados(res):
    RESULTS_DIR = CONFIG["OUTPUT_DIR"]
    CSV_DIR = os.path.join(RESULTS_DIR, "01_csv")

    os.makedirs(CSV_DIR, exist_ok=True)

    # ------------------------------------------------------------
    # Exportar resultados principales
    # ------------------------------------------------------------

    res["acciones_df"].to_csv(os.path.join(CSV_DIR, "acciones_drones.csv"), index=False)
    res["drones_estado_df"].to_csv(os.path.join(CSV_DIR, "estado_drones_por_k.csv"), index=False)
    res["sectores_estado_df"].to_csv(os.path.join(CSV_DIR, "estado_sectores_por_k.csv"), index=False)
    res["eventos_df"].to_csv(os.path.join(CSV_DIR, "eventos_simulados.csv"), index=False)
    res["metricas_df"].to_csv(os.path.join(CSV_DIR, "metricas_operativas.csv"), index=False)
    res["salidas_df"].to_csv(os.path.join(CSV_DIR, "salidas_ejecutadas.csv"), index=False)
    res["igniciones_eval_df"].to_csv(os.path.join(CSV_DIR, "igniciones_evaluadas.csv"), index=False)
    res["metricas_resultado_df"].to_csv(os.path.join(CSV_DIR, "metricas_resultado.csv"), index=False)

    # ------------------------------------------------------------
    # Exportar datos usados
    # ------------------------------------------------------------

    res["sectores_df"].to_csv(os.path.join(CSV_DIR, "sectores_con_riesgo_conaf.csv"), index=False)
    res["hubs_df"].to_csv(os.path.join(CSV_DIR, "estaciones_carga.csv"), index=False)
    res["drones_df"].to_csv(os.path.join(CSV_DIR, "drones_simulados.csv"), index=False)
    res["clima_df"].to_csv(os.path.join(CSV_DIR, "clima_pronostico_usado.csv"), index=False)
    res["clima_obs_df"].to_csv(os.path.join(CSV_DIR, "clima_observado_usado.csv"), index=False)
    res["conaf_riesgo_df"].to_csv(os.path.join(CSV_DIR, "riesgo_historico_conaf_por_comuna.csv"), index=False)

    # ------------------------------------------------------------
    # README
    # ------------------------------------------------------------

    config = res["config"]
    readme_text = f"""EcoAlert — Resultados de la simulación

Carpeta:
resultados → 01_csv

Contenido:
- acciones_drones.csv: decisión del solver y acción ejecutada por ciclo k y dron.
- estado_drones_por_k.csv: batería de cada dron por ciclo.
- estado_sectores_por_k.csv: prioridad, clima y tiempo sin vigilancia por sector.
- eventos_simulados.csv: detecciones de igniciones por ciclo.
- metricas_operativas.csv: métricas de proceso por ciclo.
- metricas_resultado.csv: tasa de detección, latencia y anticipación frente a la detección registrada.
- igniciones_evaluadas.csv: igniciones del período, si eran alcanzables y si se detectaron.
- salidas_ejecutadas.csv: salidas del simulador, con viento y consumo pronosticados y observados.
- sectores_con_riesgo_conaf.csv: sectores con riesgo histórico asignado.
- estaciones_carga.csv: estaciones de carga usadas en la simulación.
- drones_simulados.csv: parámetros de la flota simulada.
- clima_pronostico_usado.csv: pronóstico horario que usó la política.
- clima_observado_usado.csv: clima con que avanzó el simulador.
- riesgo_historico_conaf_por_comuna.csv: indicador territorial calculado desde registros CONAF.

Modo: {config['MODO']} | Inicio: {res['clima_df']['datetime'].min()}
Clima: {res['fuente_clima']}
Igniciones: {res['fuente_igniciones']}
Sectores y riesgo: {res['fuente_riesgo']}
Posible fuga de información en las capas de riesgo: {res['posible_fuga']}

Nota:
La visualización principal del mapa se revisa en la app Streamlit, usando el selector de ciclo k.
"""

    with open(os.path.join(RESULTS_DIR, "README_resultados.txt"), "w", encoding="utf-8") as f:
        f.write(readme_text)

    return RESULTS_DIR


SIMULACION_PATH = os.path.join(CONFIG["OUTPUT_DIR"], "ultima_simulacion.pkl")


def guardar_simulacion(res, path=SIMULACION_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(res, f)


def cargar_simulacion(path=SIMULACION_PATH):
    with open(path, "rb") as f:
        return pickle.load(f)
