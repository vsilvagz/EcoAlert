# Backtest por temporada.
#
# Simula hora a hora el período de mayor actividad de cada temporada (por defecto, de octubre a
# marzo) con el registro de igniciones (data/igniciones.csv), el pronóstico archivado para decidir
# y el reanálisis ERA5 para ejecutar, y compara políticas de despacho sobre las mismas igniciones.
# El riesgo histórico de las celdas usa solo igniciones anteriores al inicio de la temporada.
#
# Uso:
#   python -m ecoalert.backtest --temporadas 2023-2024 2024-2025 --politicas ecoalert greedy rotacion
#   python -m ecoalert.backtest --temporadas 2023-2024 --solo-clima      (solo descarga el clima)
#   python -m ecoalert.backtest --temporadas 2023-2024 --politicas greedy --drones 6 12 18
#   python -m ecoalert.backtest --temporadas 2024-02-01_2024-02-10       (período corto)
#
# Resultados en resultados/backtest/:
#   resumen.csv                         una fila por temporada, política y tamaño de flota
#   comparacion.csv                     igniciones detectadas por una política y no por la otra
#   <temporada>_<politica>_<n>drones_igniciones.csv y ..._ciclos.csv
# Una simulación interrumpida continúa desde el último punto de control al volver a ejecutarla.

import argparse
import hashlib
import math
import pickle
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ecoalert.clima import (
    URL_ERA5, URL_HISTORICAL_FORECAST, URL_PREVIOUS_RUNS, _agregar_riesgo, _expandir_a_celdas,
    _puntos_clima, descargar_openmeteo_periodo, generar_clima_simulado, recortar_y_completar,
)
from ecoalert.config import CONFIG, ESCENARIO_DIR
from ecoalert.igniciones import detectar_igniciones, evaluar_igniciones, preparar_igniciones
from ecoalert.politicas import POLITICAS
from ecoalert.red import crear_estado_inicial, distancia_km
from ecoalert.rutas import FRACCION_AUTONOMIA
from ecoalert.resultados import intervalo_wilson
from ecoalert.simulacion import construir_escenario, ejecutar_ciclo

SALIDA_DIR = Path(CONFIG["OUTPUT_DIR"]) / "backtest"
CLIMA_DIR = ESCENARIO_DIR / "clima"
CICLOS_POR_CONTROL = 24
PAUSA_ENTRE_CONSULTAS_S = 2.0
ESPERAS_REINTENTO_S = (10, 30, 60, 120, 240)


def _descargar_con_reintentos(url, punto, inicio, fin, config, sufijo):
    """
    Descarga la serie de un punto y reintenta ante cortes de conexión o límite de consultas.
    La API cuenta una consulta de varios meses como varias consultas; si responde 429 (límite
    por minuto u hora) o corta la conexión, se espera y se vuelve a intentar.
    """
    for intento, espera in enumerate((*ESPERAS_REINTENTO_S, None), 1):
        try:
            return descargar_openmeteo_periodo(url, punto, inicio, fin, config["TIMEZONE"], sufijo)
        except requests.exceptions.RequestException as e:
            if espera is None:
                raise RuntimeError(
                    f"No fue posible descargar el clima del punto {punto['sector_id']} tras {intento} intentos. "
                    "Lo ya descargado queda guardado; vuelva a ejecutar el comando más tarde."
                ) from e
            codigo = getattr(getattr(e, "response", None), "status_code", None)
            motivo = "límite de consultas de la API" if codigo == 429 else type(e).__name__
            print(f"    {motivo} en el punto {punto['sector_id']}; nuevo intento en {espera} s")
            time.sleep(espera)


def periodo_temporada(temporada, config=CONFIG):
    """
    '2023-2024' → (inicio, fin) con fin exclusivo, según BACKTEST_MES_INICIO y BACKTEST_MES_FIN.
    Un período corto se indica con sus fechas de inicio y término (incluido) separadas por '_',
    por ejemplo '2024-02-01_2024-02-10'.
    """
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{4}-\d{2}-\d{2}", temporada):
        desde, hasta = (pd.Timestamp(x) for x in temporada.split("_"))
        if hasta < desde:
            raise ValueError(f"Período inválido: {temporada}.")
        return desde, hasta + pd.Timedelta(days=1)
    anio = int(temporada.split("-")[0])
    mes_ini, mes_fin = config["BACKTEST_MES_INICIO"], config["BACKTEST_MES_FIN"]
    inicio = pd.Timestamp(year=anio if mes_ini >= 7 else anio + 1, month=mes_ini, day=1)
    ultimo = pd.Timestamp(year=anio if mes_fin >= 7 else anio + 1, month=mes_fin, day=1)
    return inicio, ultimo + pd.offsets.MonthBegin(1)


def _huella(*partes):
    return hashlib.sha1(repr(partes).encode()).hexdigest()[:8]


def clima_temporada(puntos, inicio, fin, config=CONFIG):
    """
    Pronóstico archivado (lo que usa la política) y ERA5 (lo que usa el simulador) por punto de
    clima, entre inicio y fin más el horizonte. Se descarga una vez y se guarda en
    data/escenario/clima/. Si la descarga falla, se detiene: un backtest con clima sintético no
    representa la temporada. Con FUENTE_PRONOSTICO_BACKTEST = "era5", la política decide con el
    mismo ERA5 que ejecuta el simulador (pronóstico perfecto, cota optimista del efecto del clima).
    """
    fin_total = fin + pd.Timedelta(hours=config["HORIZON"])
    fuente_pron = config["FUENTE_PRONOSTICO_BACKTEST"]
    huella = _huella(puntos[["sector_id", "lat", "lon"]].round(5).values.tolist())
    base = f"{inicio:%Y%m%d}_{fin:%Y%m%d}_{huella}"
    ruta_pron = CLIMA_DIR / f"pronostico_{fuente_pron}_{base}.csv"
    ruta_obs = CLIMA_DIR / f"era5_{base}.csv"

    if fuente_pron == "previous_day1":
        url_pron, sufijo = URL_PREVIOUS_RUNS, "_previous_day1"
    else:
        url_pron, sufijo = URL_HISTORICAL_FORECAST, ""

    series = {}
    fuentes = [("ERA5", ruta_obs, URL_ERA5, "")]
    if fuente_pron != "era5":
        fuentes.insert(0, ("pronóstico", ruta_pron, url_pron, sufijo))
    for nombre, ruta, url, suf in fuentes:
        if ruta.exists():
            df = pd.read_csv(ruta, parse_dates=["datetime"])
        else:
            print(f"Descargando {nombre} de Open-Meteo para {len(puntos)} puntos ({inicio.date()} a {fin.date()})...")
            # Cada punto se guarda al descargarlo, para no repetir lo ya descargado si la descarga se corta.
            dir_partes = CLIMA_DIR / f"{ruta.stem}_puntos"
            dir_partes.mkdir(parents=True, exist_ok=True)
            partes = []
            for i, (_, p) in enumerate(puntos.iterrows(), 1):
                ruta_punto = dir_partes / f"{p['sector_id']}.csv"
                if ruta_punto.exists():
                    partes.append(pd.read_csv(ruta_punto, parse_dates=["datetime"]))
                    continue
                parte = _descargar_con_reintentos(url, p, inicio, fin_total, config, suf)
                parte.to_csv(ruta_punto, index=False)
                partes.append(parte)
                time.sleep(PAUSA_ENTRE_CONSULTAS_S)
                if i % 10 == 0:
                    print(f"  {i}/{len(puntos)} puntos")
            df = pd.concat(partes, ignore_index=True)
            df.to_csv(ruta, index=False)
            for archivo in dir_partes.glob("*.csv"):
                archivo.unlink()
            dir_partes.rmdir()
        df = recortar_y_completar(df, inicio, fin_total)
        horas = df["datetime"].nunique()
        esperadas = int((fin_total - inicio) / pd.Timedelta(hours=1))
        if horas < esperadas or df[["viento", "precipitacion"]].isna().any().any():
            raise RuntimeError(
                f"El {nombre} descargado cubre {horas} de {esperadas} horas o tiene valores faltantes. "
                f"Revise el archivo {ruta.name} o la disponibilidad de la API para esas fechas."
            )
        series[nombre] = df
    if fuente_pron != "era5":
        a, b = series["pronóstico"], series["ERA5"]
        if len(a) == len(b) and np.allclose(a["viento"].values, b["viento"].values) \
                and np.allclose(a["temperatura"].values, b["temperatura"].values):
            raise RuntimeError(
                f"El pronóstico y ERA5 de {inicio.date()} a {fin.date()} son idénticos: la descarga no "
                f"distinguió los modelos. Borre {ruta_obs.name} y vuelva a ejecutar el comando."
            )
    if fuente_pron == "era5":
        return series["ERA5"].copy(), series["ERA5"], "pronóstico perfecto (ERA5), observado ERA5 (Open-Meteo)"
    fuente = f"pronóstico {fuente_pron}, observado ERA5 (Open-Meteo)"
    return series["pronóstico"], series["ERA5"], fuente


def celdas_alcanzables(sectores_df, hubs_df, drones_df):
    """Celdas a las que algún dron puede ir y volver desde su estación con su autonomía."""
    hubs = hubs_df.set_index("hub_id")
    alcanzables = set()
    for _, d in drones_df.iterrows():
        h = hubs.loc[d["hub_base"]]
        alcance_km = FRACCION_AUTONOMIA * d["autonomia_min"] / 60 * d["velocidad_kmh"] / 2
        dist = distancia_km(sectores_df["lat"].values, sectores_df["lon"].values, h["lat"], h["lon"])
        alcanzables.update(sectores_df["sector_id"].values[dist <= alcance_km])
    return alcanzables


def preparar_temporada(temporada, politica, config=CONFIG, clima_sintetico=False):
    """Escenario, clima, igniciones y configuración de una temporada y política."""
    inicio, fin = periodo_temporada(temporada, config)
    n_horas = int((fin - inicio) / pd.Timedelta(hours=1))
    cfg = {**config, "MODO": "backtest", "T0": inicio.strftime("%Y-%m-%d %H:%M"), "K_SIM": n_horas,
           "REPRESENTACION": "grilla", "POLITICA": politica}
    esc = construir_escenario(cfg)
    if esc["igniciones_hist"] is None:
        raise RuntimeError("El backtest por temporada requiere el registro data/igniciones.csv.")

    puntos = _puntos_clima(esc["sectores_df"])
    if clima_sintetico:
        sint = generar_clima_simulado(puntos, {**cfg, "K_SIM": n_horas}, seed=cfg["SEED"])
        pron, obs, fuente = sint, sint.copy(), "serie sintética (solo para probar el flujo)"
    else:
        pron, obs, fuente = clima_temporada(puntos, inicio, fin, cfg)
    clima_df = _agregar_riesgo(_expandir_a_celdas(pron, esc["sectores_df"]), esc["sectores_df"])
    clima_obs_df = _agregar_riesgo(_expandir_a_celdas(obs, esc["sectores_df"]), esc["sectores_df"])

    igniciones, _ = preparar_igniciones(
        inicio, n_horas, cfg, esc["igniciones_hist"], esc["capa_riesgo"], clima_obs_df, esc["sectores_df"],
    )
    alcanzables = celdas_alcanzables(esc["sectores_df"], esc["hubs_df"], esc["drones_df"])
    igniciones["alcanzable_flota"] = [any(c in alcanzables for c in x) for x in igniciones["sectores_alcanzables"]]
    return {"alcanzables": alcanzables, "cfg": cfg, "inicio": inicio, "n_horas": n_horas, "escenario": esc, "clima_df": clima_df,
            "clima_obs_df": clima_obs_df, "fuente_clima": fuente, "igniciones": igniciones}


def _fila_ciclo(k, data_k, result, estado, salidas_k, eventos, alcanzables):
    """
    Indicadores livianos de un ciclo (sin guardar el modelo completo). El tiempo sin monitoreo y
    las celdas sobre el SLA se cuentan solo en las celdas al alcance de la flota: las demás nunca
    se visitan y su tiempo sin monitoreo crece sin límite con cualquier política.
    """
    acciones = result["actions"]
    ejecutadas = [s for s in salidas_k if not s["cancelada_clima"]]
    G, D = [g for g in data_k["G"] if g in alcanzables], data_k["D"]
    return {
        "k": k,
        "datetime": data_k["datetime"],
        "salidas": len({s["salida_id"] for s in ejecutadas}),
        "salidas_canceladas_clima": len({s["salida_id"] for s in salidas_k if s["cancelada_clima"]}),
        "salidas_sin_bateria": len({s["salida_id"] for s in salidas_k if s.get("sin_bateria")}),
        "cargas": sum(a["tipo"] == "carga" for a in acciones),
        "celdas_monitoreadas": len({s["sector"] for s in ejecutadas}),
        "distancia_km": sum(a.get("dist_km", 0.0) for a in acciones if a["tipo"] == "monitoreo"),
        "bateria_minima": min(estado["bateria"][d] for d in D),
        "age_promedio_min": float(np.mean([estado["age"][g] for g in G])),
        "age_maximo_min": float(max(estado["age"][g] for g in G)),
        "celdas_sobre_sla": sum(estado["age"][g] > data_k["L"][g] for g in G),
        "detecciones": len(eventos),
        "decision_s": result.get("decision_s", np.nan),
        "respaldo_greedy": bool(result.get("respaldo_greedy", False)),
    }


def nombre_corrida(temporada, politica, config, etiqueta=None):
    """Prefijo de los archivos de una corrida: temporada, política, flota y, si hay, una etiqueta."""
    nombre = f"{temporada}_{politica}_{config['N_DRONES']}drones"
    return f"{nombre}_{etiqueta}" if etiqueta else nombre


def simular_temporada(temporada, politica, config=CONFIG, clima_sintetico=False, salida_dir=SALIDA_DIR,
                      etiqueta=None, mostrar_avance=True):
    """
    Simula una temporada con una política. Devuelve (igniciones evaluadas, ciclos, fuente del clima).

    Además de la detección (que depende de PROB_DETECCION), registra la primera visita de la
    flota a la celda de cada ignición dentro de la ventana de detección, sin el sorteo de
    detección: es una medida con menos ruido para comparar configuraciones.
    """
    prep = preparar_temporada(temporada, politica, config, clima_sintetico)
    cfg, esc, inicio = prep["cfg"], prep["escenario"], prep["inicio"]
    igniciones = prep["igniciones"]
    clima_obs_por_hora = {pd.Timestamp(dt): df for dt, df in prep["clima_obs_df"].groupby("datetime")}
    cfg_visita = {**cfg, "PROB_DETECCION": 1.0}
    nombre = nombre_corrida(temporada, politica, cfg, etiqueta)

    salida_dir.mkdir(parents=True, exist_ok=True)
    control = salida_dir / f"en_curso_{nombre}.pkl"
    huella = _huella(sorted((k, str(v)) for k, v in cfg.items()), prep["fuente_clima"],
                     igniciones["ignicion_id"].tolist(), esc["sectores_df"]["riesgo_hist"].round(6).tolist())
    k0, filas = 0, []
    estado, detectadas, visitadas = crear_estado_inicial(esc["drones_df"], esc["sectores_df"]), {}, {}
    if control.exists():
        with open(control, "rb") as f:
            guardado = pickle.load(f)
        if guardado["huella"] == huella:
            k0, estado, filas = guardado["k"], guardado["estado"], guardado["filas"]
            detectadas, visitadas = guardado["detectadas"], guardado["visitadas"]
            print(f"Continuando {nombre} desde la hora {k0} de {prep['n_horas']}.")

    print(f"{temporada} / {POLITICAS[politica]} / {cfg['N_DRONES']} drones"
          + (f" / {etiqueta}" if etiqueta else "")
          + f": {prep['n_horas']} horas desde {inicio.date()}, {len(igniciones)} igniciones, "
          f"clima: {prep['fuente_clima']}.")
    t_inicio = time.perf_counter()
    for k in range(k0, prep["n_horas"]):
        dt = inicio + pd.Timedelta(hours=k)
        data_k, result, estado, salidas_k, eventos = ejecutar_ciclo(
            k, estado, esc, prep["clima_df"], clima_obs_por_hora.get(dt), igniciones, detectadas, cfg,
        )
        detectar_igniciones(salidas_k, igniciones, visitadas, cfg_visita)
        filas.append(_fila_ciclo(k, data_k, result, estado, salidas_k, eventos, prep["alcanzables"]))

        if (k + 1) % CICLOS_POR_CONTROL == 0 or k + 1 == prep["n_horas"]:
            with open(control, "wb") as f:
                pickle.dump({"huella": huella, "k": k + 1, "estado": estado, "detectadas": detectadas,
                             "visitadas": visitadas, "filas": filas}, f)
            if mostrar_avance:
                ritmo = (time.perf_counter() - t_inicio) / (k + 1 - k0)
                restante = (prep["n_horas"] - k - 1) * ritmo / 60
                print(f"  {dt:%Y-%m-%d}: {len(detectadas)} detectadas | {ritmo:.2f} s por hora | "
                      f"faltan ~{restante:.0f} min")

    ev = evaluar_igniciones(igniciones, detectadas)
    ev["primera_visita_min"] = ev["ignicion_id"].map({i: v["latencia_min"] for i, v in visitadas.items()})
    ciclos = pd.DataFrame(filas)
    ev.to_csv(salida_dir / f"{nombre}_igniciones.csv", index=False)
    ciclos.to_csv(salida_dir / f"{nombre}_ciclos.csv", index=False)
    control.unlink(missing_ok=True)
    return ev, ciclos, prep["fuente_clima"]


def latencia_visita_acotada(ev, config=CONFIG):
    """
    Minutos hasta la primera visita a la celda de cada ignición evaluable, con las no visitadas
    dentro de la ventana de detección contadas como la ventana completa. Menor es mejor.
    """
    evaluables = ev[ev["alcanzable"] & ev["ventana_completa"]]
    ventana = 60.0 * config["VENTANA_DETECCION_H"]
    return evaluables.set_index("ignicion_id")["primera_visita_min"].fillna(ventana).clip(upper=ventana)


def resumir(temporada, politica, ev, ciclos, fuente_clima, config=CONFIG):
    """Una fila de indicadores para una temporada, política y tamaño de flota."""
    evaluables = ev[ev["alcanzable"] & ev["ventana_completa"]]
    n = len(evaluables)
    det = evaluables[evaluables["detectada"]]
    li, ls = intervalo_wilson(len(det), n)
    lat = det["latencia_min"]
    al_flota = evaluables[evaluables["alcanzable_flota"]]
    return {
        "temporada": temporada,
        "politica": politica,
        "drones": int(config["N_DRONES"]),
        "igniciones": len(ev),
        "igniciones_en_celdas": n,
        "igniciones_al_alcance_flota": len(al_flota),
        "detectadas": len(det),
        "deteccion_%": 100 * len(det) / n if n else np.nan,
        "deteccion_IC95_inf_%": 100 * li,
        "deteccion_IC95_sup_%": 100 * ls,
        "deteccion_al_alcance_flota_%": 100 * al_flota["detectada"].mean() if len(al_flota) else np.nan,
        "detectadas_1h_%": 100 * (lat <= 60).sum() / n if n else np.nan,
        "detectadas_2h_%": 100 * (lat <= 120).sum() / n if n else np.nan,
        "latencia_mediana_min": float(lat.median()) if len(lat) else np.nan,
        "visitadas_%": 100 * evaluables["primera_visita_min"].notna().mean() if n else np.nan,
        "latencia_visita_acotada_min": float(latencia_visita_acotada(ev, config).mean()) if n else np.nan,
        "salidas": int(ciclos["salidas"].sum()),
        "distancia_km": float(ciclos["distancia_km"].sum()),
        "salidas_canceladas_clima": int(ciclos["salidas_canceladas_clima"].sum()),
        "salidas_sin_bateria": int(ciclos["salidas_sin_bateria"].sum()),
        "celdas_sobre_sla_promedio": float(ciclos["celdas_sobre_sla"].mean()),
        "age_promedio_min": float(ciclos["age_promedio_min"].mean()),
        "horas_con_respaldo_greedy": int(ciclos["respaldo_greedy"].sum()),
        "decision_s_promedio": float(ciclos["decision_s"].mean()),
        "decision_s_maximo": float(ciclos["decision_s"].max()),
        "clima": fuente_clima,
    }


def _mcnemar_exacto(b, c):
    """Valor p bilateral de la prueba exacta de McNemar con b y c pares discordantes."""
    n = b + c
    if n == 0:
        return 1.0
    cola = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * cola)


def comparar(evs, referencia="ecoalert"):
    """
    Comparación pareada por ignición entre la política de referencia y cada una de las otras,
    en las mismas igniciones evaluables de cada temporada.
    """
    filas = []
    for (temporada, politica, drones), ev in evs.items():
        if politica == referencia or (temporada, referencia, drones) not in evs:
            continue
        a = evs[(temporada, referencia, drones)].set_index("ignicion_id")
        o = ev.set_index("ignicion_id")
        ids = a.index[a["alcanzable"] & a["ventana_completa"]]
        da, do = a.loc[ids, "detectada"].astype(bool), o.loc[ids, "detectada"].astype(bool)
        solo_ref, solo_otra = int((da & ~do).sum()), int((~da & do).sum())
        filas.append({
            "temporada": temporada,
            "drones": drones,
            "referencia": referencia,
            "politica": politica,
            "igniciones": len(ids),
            "ambas": int((da & do).sum()),
            f"solo_{referencia}": solo_ref,
            "solo_politica": solo_otra,
            "ninguna": int((~da & ~do).sum()),
            "p_mcnemar": _mcnemar_exacto(solo_ref, solo_otra),
        })
    return pd.DataFrame(filas)


def _actualizar_csv(ruta, nuevo, claves):
    """Agrega filas a un CSV y reemplaza las que tienen las mismas claves."""
    if ruta.exists() and len(nuevo):
        previo = pd.read_csv(ruta)
        llaves = set(map(tuple, nuevo[claves].astype(str).values))
        previo = previo[[tuple(x) not in llaves for x in previo[claves].astype(str).values]]
        nuevo = pd.concat([previo, nuevo], ignore_index=True)
    nuevo.sort_values(claves).to_csv(ruta, index=False)
    return nuevo


def main():
    parser = argparse.ArgumentParser(description="Backtest de EcoAlert por temporada.")
    parser.add_argument("--temporadas", nargs="+", required=True,
                        help="por ejemplo 2023-2024 2024-2025, o un período corto como 2024-02-01_2024-02-10")
    parser.add_argument("--politicas", nargs="+", default=list(POLITICAS), choices=list(POLITICAS))
    parser.add_argument("--pronostico", choices=["historical_forecast", "previous_day1", "era5"],
                        default=CONFIG["FUENTE_PRONOSTICO_BACKTEST"],
                        help="pronóstico con que decide la política; era5 = pronóstico perfecto")
    parser.add_argument("--drones", nargs="+", type=int, default=[CONFIG["N_DRONES"]],
                        help="tamaños de flota a simular, por ejemplo 6 12 18")
    parser.add_argument("--pesos", nargs=3, type=float, metavar=("HIST", "CLIMA", "AGE"),
                        help="pesos de la prioridad (riesgo histórico, clima, tiempo sin monitoreo); "
                             "por defecto, los de config.py")
    parser.add_argument("--solo-clima", action="store_true", help="solo descarga y valida el clima")
    parser.add_argument("--clima-sintetico", action="store_true",
                        help="usa clima sintético; sirve para probar el flujo, no para evaluar")
    args = parser.parse_args()
    config = {**CONFIG, "FUENTE_PRONOSTICO_BACKTEST": args.pronostico}
    if args.pesos:
        if abs(sum(args.pesos) - 1) > 1e-6:
            raise SystemExit("Los tres pesos deben sumar 1.")
        config.update(dict(zip(("PESO_RIESGO_HIST", "PESO_RIESGO_CLIMA", "PESO_AGE"), args.pesos)))

    if args.solo_clima:
        for temporada in args.temporadas:
            prep = preparar_temporada(temporada, "ecoalert", config)
            print(f"{temporada}: clima listo ({prep['n_horas']} horas), {len(prep['igniciones'])} igniciones.")
        return

    evs, resumen = {}, []
    claves = ["temporada", "politica", "drones"]
    for temporada in args.temporadas:
        for drones in args.drones:
            cfg = {**config, "N_DRONES": drones}
            for politica in args.politicas:
                ev, ciclos, fuente = simular_temporada(temporada, politica, cfg, args.clima_sintetico)
                evs[(temporada, politica, drones)] = ev
                resumen.append(resumir(temporada, politica, ev, ciclos, fuente, cfg))
                print(pd.Series(resumen[-1]).to_string(), "\n")
            # Se guarda al terminar cada flota, para no perder lo hecho si se interrumpe después.
            _actualizar_csv(SALIDA_DIR / "resumen.csv", pd.DataFrame(resumen), claves)

    resumen = _actualizar_csv(SALIDA_DIR / "resumen.csv", pd.DataFrame(resumen), claves)
    comparacion = comparar(evs)
    if len(comparacion):
        comparacion = _actualizar_csv(SALIDA_DIR / "comparacion.csv", comparacion, claves)
    columnas = ["temporada", "politica", "drones", "igniciones_en_celdas", "deteccion_%", "deteccion_IC95_inf_%",
                "deteccion_IC95_sup_%", "deteccion_al_alcance_flota_%", "detectadas_1h_%", "latencia_mediana_min",
                "latencia_visita_acotada_min", "salidas", "distancia_km"]
    print(resumen[columnas].round(1).to_string(index=False))
    if len(comparacion):
        print()
        print(comparacion.round(3).to_string(index=False))
    print(f"\nResultados en {SALIDA_DIR}")


if __name__ == "__main__":
    main()
