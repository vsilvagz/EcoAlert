# Ajuste de los pesos de la prioridad operacional (riesgo histórico, riesgo climático y tiempo
# sin monitoreo) con el backtest por temporada.
#
# El MILP tarda horas por temporada, así que el ajuste se hace en dos etapas:
#   1. Filtro: todas las combinaciones de una grilla de pesos con la política greedy, que usa la
#      misma prioridad y las mismas rutas candidatas que EcoAlert y corre en minutos.
#   2. Confirmación: las mejores combinaciones del filtro, y los pesos actuales, con el MILP.
# Las temporadas de ajuste (por defecto 2021-2022 y 2022-2023) deben ser distintas de las de
# evaluación final, para no elegir pesos que solo funcionan en las temporadas evaluadas.
#
# Uso:
#   python -m ecoalert.ajuste_pesos --procesos 4
#   python -m ecoalert.ajuste_pesos --politica ecoalert --mejores 3
#
# Criterio: minutos promedio hasta la primera visita a la celda de cada ignición, con las no
# visitadas en la ventana de detección contadas como la ventana completa (6 h). No depende del
# sorteo de detección, así que tiene menos ruido que la tasa de detección. Cada combinación se
# compara con los pesos actuales ignición por ignición (diferencia pareada con IC 95 %).
#
# Resultados en resultados/ajuste_pesos/: ranking_<politica>_<n>drones.csv (filtro) y
# confirmacion_<politica>_<n>drones.csv (etapa con --mejores).

import argparse
import itertools
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from ecoalert.backtest import latencia_visita_acotada, preparar_temporada, simular_temporada
from ecoalert.config import CONFIG

SALIDA_DIR = Path(CONFIG["OUTPUT_DIR"]) / "ajuste_pesos"
TEMPORADAS_AJUSTE = ("2021-2022", "2022-2023")
CLAVES_PESOS = ("PESO_RIESGO_HIST", "PESO_RIESGO_CLIMA", "PESO_AGE")


def pesos_actuales(config=CONFIG):
    return tuple(round(float(config[k]), 2) for k in CLAVES_PESOS)


def grilla_pesos(paso=0.2, config=CONFIG):
    """Combinaciones (riesgo histórico, clima, tiempo sin monitoreo) que suman 1, más los pesos actuales."""
    n = round(1 / paso)
    combinaciones = {
        (round(i * paso, 2), round(j * paso, 2), round((n - i - j) * paso, 2))
        for i, j in itertools.product(range(n + 1), repeat=2) if i + j <= n
    }
    combinaciones.add(pesos_actuales(config))
    return sorted(combinaciones)


def etiqueta_pesos(pesos):
    h, c, a = pesos
    return f"h{h:.2f}_c{c:.2f}_a{a:.2f}"


def evaluar_combinacion(pesos, temporadas, politica, config):
    """Simula las temporadas con unos pesos. Devuelve (pesos, igniciones evaluadas de todas las temporadas)."""
    cfg = {**config, **dict(zip(CLAVES_PESOS, pesos))}
    evs = []
    for temporada in temporadas:
        ev, _, _ = simular_temporada(temporada, politica, cfg, salida_dir=SALIDA_DIR,
                                     etiqueta=etiqueta_pesos(pesos), mostrar_avance=False)
        evs.append(ev.assign(temporada=temporada))
    return pesos, pd.concat(evs, ignore_index=True)


def indicadores(pesos, ev, referencia, config):
    """Indicadores de una combinación y su diferencia pareada con la combinación de referencia."""
    lat = latencia_visita_acotada(ev, config)
    evaluables = ev[ev["alcanzable"] & ev["ventana_completa"]]
    fila = {
        "peso_riesgo_hist": pesos[0],
        "peso_riesgo_clima": pesos[1],
        "peso_age": pesos[2],
        "actual": pesos == pesos_actuales(config),
        "igniciones": len(lat),
        "latencia_visita_acotada_min": lat.mean(),
        "visitadas_%": 100 * evaluables["primera_visita_min"].notna().mean(),
        "deteccion_%": 100 * evaluables["detectada"].mean(),
        "detectadas_1h_%": 100 * (evaluables["latencia_min"] <= 60).mean(),
    }
    if referencia is not None:
        d = (lat - latencia_visita_acotada(referencia, config).reindex(lat.index)).dropna()
        error = 1.96 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
        fila.update({
            "dif_vs_actual_min": d.mean(),
            "dif_IC95_inf_min": d.mean() - error,
            "dif_IC95_sup_min": d.mean() + error,
        })
    return fila


def main():
    parser = argparse.ArgumentParser(description="Ajuste de pesos de la prioridad con el backtest.")
    parser.add_argument("--temporadas", nargs="+", default=list(TEMPORADAS_AJUSTE))
    parser.add_argument("--politica", choices=["greedy", "ecoalert"], default="greedy")
    parser.add_argument("--paso", type=float, default=0.2, help="paso de la grilla de pesos")
    parser.add_argument("--mejores", type=int, default=None,
                        help="evalúa solo las N mejores combinaciones del ranking greedy (y los pesos actuales)")
    parser.add_argument("--drones", type=int, default=CONFIG["N_DRONES"])
    parser.add_argument("--procesos", type=int, default=1, help="simulaciones en paralelo")
    args = parser.parse_args()
    config = {**CONFIG, "N_DRONES": args.drones}
    SALIDA_DIR.mkdir(parents=True, exist_ok=True)

    if args.mejores:
        ruta_greedy = SALIDA_DIR / f"ranking_greedy_{args.drones}drones.csv"
        if not ruta_greedy.exists():
            raise SystemExit(f"Falta {ruta_greedy.name}: ejecute primero el filtro con la política greedy.")
        ranking = pd.read_csv(ruta_greedy)
        combinaciones = [tuple(round(float(x), 2) for x in r)
                         for r in ranking[["peso_riesgo_hist", "peso_riesgo_clima", "peso_age"]].values[: args.mejores]]
        if pesos_actuales(config) not in combinaciones:
            combinaciones.append(pesos_actuales(config))
    else:
        combinaciones = grilla_pesos(args.paso, config)

    # Construye una vez las celdas y el clima de cada temporada, antes de simular en paralelo.
    for temporada in args.temporadas:
        preparar_temporada(temporada, args.politica, config)
    print(f"{len(combinaciones)} combinaciones × {len(args.temporadas)} temporadas con la política "
          f"{args.politica} y {args.drones} drones, {args.procesos} en paralelo.")

    resultados, t0 = {}, time.perf_counter()
    if args.procesos > 1:
        with ProcessPoolExecutor(max_workers=args.procesos) as pool:
            tareas = [pool.submit(evaluar_combinacion, p, args.temporadas, args.politica, config) for p in combinaciones]
            for i, tarea in enumerate(as_completed(tareas), 1):
                pesos, ev = tarea.result()
                resultados[pesos] = ev
                print(f"[{i}/{len(combinaciones)}] {etiqueta_pesos(pesos)} listo ({(time.perf_counter() - t0) / 60:.0f} min)")
    else:
        for i, p in enumerate(combinaciones, 1):
            pesos, ev = evaluar_combinacion(p, args.temporadas, args.politica, config)
            resultados[pesos] = ev
            print(f"[{i}/{len(combinaciones)}] {etiqueta_pesos(pesos)} listo ({(time.perf_counter() - t0) / 60:.0f} min)")

    referencia = resultados.get(pesos_actuales(config))
    ranking = pd.DataFrame([indicadores(p, ev, referencia, config) for p, ev in resultados.items()])
    ranking = ranking.sort_values(["latencia_visita_acotada_min", "deteccion_%"], ascending=[True, False])
    prefijo = "confirmacion" if args.mejores else "ranking"
    ruta = SALIDA_DIR / f"{prefijo}_{args.politica}_{args.drones}drones.csv"
    ranking.to_csv(ruta, index=False)
    print()
    print(ranking.round(2).head(12).to_string(index=False))
    mejor = ranking.iloc[0]
    if mejor["actual"]:
        print("\nLos pesos actuales son los mejores de la grilla.")
    elif mejor.get("dif_IC95_sup_min", np.nan) < 0:
        print(f"\nLa mejor combinación reduce la latencia de visita en {-mejor['dif_vs_actual_min']:.0f} min "
              "respecto de los pesos actuales, con un IC 95 % que excluye el 0.")
    else:
        print("\nNinguna combinación mejora a los pesos actuales con un IC 95 % que excluya el 0: "
              "la diferencia está dentro del ruido de estas temporadas.")
    print(f"Resultados en {ruta}")


if __name__ == "__main__":
    main()
