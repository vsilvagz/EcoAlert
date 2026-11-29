# Políticas de despacho de la flota.
#
# - "ecoalert": el MILP de horizonte rodante (solver.py).
# - "greedy": misma prioridad operacional y mismas rutas candidatas que EcoAlert, pero sin
#   optimización ni anticipación: cada dron, en orden, toma la ruta factible que suma más
#   prioridad en celdas que todavía nadie cubre en esa hora, y carga cuando no puede volar.
# - "rotacion": patrullaje por antigüedad, sin información de riesgo ni de clima (salvo los
#   límites de vuelo): igual que "greedy", pero el valor de una celda es solo su tiempo sin
#   monitoreo. Representa un plan de patrullaje que recorre el territorio de forma pareja.
#
# Las tres usan el mismo simulador, el mismo clima y el mismo modelo de detección, así que las
# diferencias de desempeño se deben solo a la regla de decisión.

import time

from ecoalert.config import CONFIG
from ecoalert.prioridad import agregar_parametros_rutas
from ecoalert.rutas import generar_rutas
from ecoalert.solver import resolver_ecoa_alert, resolver_ecoa_alert_rutas

POLITICAS = {
    "ecoalert": "EcoAlert (MILP de horizonte rodante)",
    "greedy": "Greedy por prioridad (sin optimización)",
    "rotacion": "Rotación por tiempo sin monitoreo (sin riesgo)",
}


def _valor_rotacion(data, config):
    """Valor de cada celda para la rotación: tiempo sin monitoreo normalizado, igual en todo el horizonte."""
    return {
        (g, t): max(data["age0"][g] / config["AGE_NORMALIZACION_MIN"], 1e-3)
        for g in data["G"] for t in range(len(data["T"]))
    }


def _despacho_greedy(data, valor, config):
    """
    Asigna una acción por dron para la hora actual. Los drones con más batería eligen primero.
    Devuelve un resultado con el mismo formato que el solver (acciones y batería prevista).
    """
    rutas = data["rutas"]
    cubiertas = set()
    cargando = {h: 0 for h in data["H"]}
    acciones, b1 = [], {}

    for d in sorted(data["D"], key=lambda d: -data["b0"][d]):
        h = data["hub_base"][d]
        b0 = data["b0"][d]
        accion = {"dron": d, "tipo": "espera", "desde": h, "hacia": h, "retorno": h,
                  "sector": None, "carga_en": None}
        mejor, mejor_valor = None, 0.0
        if not data["force_charge0"].get(d, 0) and not data["force_rest0"].get(d, 0):
            for r in data["R"].get(d, []):
                if not data["flyOK_ruta"][(d, r, 0)]:
                    continue
                v = sum(valor[(g, 0)] for g in rutas[r]["celdas"] if g not in cubiertas)
                if v > mejor_valor:
                    mejor, mejor_valor = r, v
        if mejor is not None:
            ruta = rutas[mejor]
            cubiertas.update(ruta["celdas"])
            accion = {
                "dron": d, "tipo": "monitoreo", "desde": h, "hacia": ruta["celdas"][0], "retorno": h,
                "sector": ruta["celdas"][0], "carga_en": None,
                "ruta": mejor, "celdas": list(ruta["celdas"]), "llegada_km": list(ruta["llegada_km"]),
                "dist_km": ruta["dist_km"], "energia": data["energy_ruta"][(d, mejor, 0)],
            }
            b1[d] = b0 - data["energy_ruta"][(d, mejor, 0)]
        elif b0 < data["Bmax"][d] and cargando[h] < data["C"][h]:
            cargando[h] += 1
            accion.update({"tipo": "carga", "carga_en": h})
            b1[d] = min(data["Bmax"][d], b0 + data["rho"][(d, 0)])
        else:
            b1[d] = b0
        acciones.append(accion)

    acciones.sort(key=lambda a: data["D"].index(a["dron"]))
    return {"actions": acciones, "b": {(d, 1): b1[d] for d in data["D"]},
            "obj": float("nan"), "mip_gap": float("nan"), "status": None}


def decidir(data_k, estado, politica="ecoalert", config=CONFIG):
    """
    Devuelve (data_k, resultado) para la hora actual según la política. En la representación
    "grilla", data_k se completa con las rutas candidatas y sus parámetros. resultado["decision_s"]
    es el tiempo total de la decisión (rutas candidatas incluidas), comparable entre políticas.
    """
    inicio = time.perf_counter()
    grilla = config.get("REPRESENTACION", "sectores") == "grilla"

    if politica == "ecoalert":
        if grilla:
            data_k = agregar_parametros_rutas(data_k, generar_rutas(data_k, config), estado, config)
            try:
                resultado = resolver_ecoa_alert_rutas(data_k, verbose=False)
            except RuntimeError as e:
                # Si el MILP no entrega solución en una hora, esa hora decide la política greedy
                # (factible por construcción) y queda marcada, para que una simulación larga no se
                # detenga y el número de horas afectadas se informe en los resultados.
                print(f"  {data_k['datetime']}: {e} Esta hora decide la política greedy.")
                resultado = _despacho_greedy(data_k, data_k["w"], config)
                resultado["respaldo_greedy"] = True
        else:
            resultado = resolver_ecoa_alert(data_k, verbose=False)
        resultado["decision_s"] = time.perf_counter() - inicio
        return data_k, resultado

    if politica not in POLITICAS:
        raise ValueError(f"Política desconocida: {politica}. Opciones: {', '.join(POLITICAS)}.")
    if not grilla:
        raise ValueError("Las políticas de referencia requieren REPRESENTACION = 'grilla'.")

    if politica == "rotacion":
        valor = _valor_rotacion(data_k, config)
        rutas = generar_rutas({**data_k, "w": valor}, config)
    else:
        valor = data_k["w"]
        rutas = generar_rutas(data_k, config)
    data_k = agregar_parametros_rutas(data_k, rutas, estado, config)
    resultado = _despacho_greedy(data_k, valor, config)
    resultado["decision_s"] = time.perf_counter() - inicio
    return data_k, resultado
