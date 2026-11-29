# Punto de entrada de la app Streamlit: barra lateral, pestañas y orquestación de la simulación.

import contextlib
import datetime
import io
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from ecoalert.config import CONFIG, GOES_DIR, IGNICIONES_PATH
from ecoalert.clima import construir_clima_df
from ecoalert.politicas import POLITICAS
from ecoalert.simulacion import construir_escenario, simular_horizonte_rodante
from ecoalert.resultados import (
    SIMULACION_PATH,
    cargar_simulacion,
    consolidar_resultados,
    exportar_resultados,
    guardar_simulacion,
)
from ecoalert.graficos import (
    NOMBRES_POLITICA,
    grafico_ajuste_pesos,
    grafico_deteccion_backtest,
    grafico_deteccion_por_flota,
    grafico_latencia_backtest,
    mapa_riesgo,
    visualizar_ciclo_mapa,
    visualizar_metricas_operativas,
    visualizar_panel_operativo,
    visualizar_recursos_vuelo,
)

st.set_page_config(page_title="EcoAlert", layout="wide")

ESTILO_PATH = Path(__file__).resolve().parent / "assets" / "estilo.css"
st.markdown(f"<style>{ESTILO_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

TABLAS = {
    "Acciones de drones": ("acciones_df", "acciones_drones.csv"),
    "Estado de drones por ciclo": ("drones_estado_df", "estado_drones_por_k.csv"),
    "Estado de celdas por ciclo": ("sectores_estado_df", "estado_celdas_por_k.csv"),
    "Detecciones por ciclo": ("eventos_df", "eventos_simulados.csv"),
    "Igniciones evaluadas": ("igniciones_eval_df", "igniciones_evaluadas.csv"),
    "Salidas ejecutadas": ("salidas_df", "salidas_ejecutadas.csv"),
    "Métricas de resultado": ("metricas_resultado_df", "metricas_resultado.csv"),
    "Métricas operativas": ("metricas_df", "metricas_operativas.csv"),
    "Celdas y riesgo histórico": ("sectores_df", "celdas_riesgo_historico.csv"),
    "Estaciones de carga": ("hubs_df", "estaciones_carga.csv"),
    "Flota simulada": ("drones_df", "drones_simulados.csv"),
    "Pronóstico climático usado": ("clima_df", "clima_pronostico_usado.csv"),
    "Clima observado usado": ("clima_obs_df", "clima_observado_usado.csv"),
}


@st.cache_data(show_spinner="Construyendo escenario: celdas, riesgo y estaciones de carga...")
def obtener_escenario(modo, t0, usar_goes=CONFIG["USAR_GOES"], datos=None, representacion=CONFIG["REPRESENTACION"],
                      n_drones=CONFIG["N_DRONES"]):
    # datos (versión de los archivos de entrada) forma parte de la clave de caché: si cambian
    # las igniciones o las detecciones GOES, el escenario se reconstruye.
    return construir_escenario(
        {**CONFIG, "MODO": modo, "T0": t0, "USAR_GOES": usar_goes, "REPRESENTACION": representacion,
         "N_DRONES": n_drones}
    )


def version_datos():
    """Fecha de modificación de los archivos de igniciones y GOES."""
    archivos = [IGNICIONES_PATH] + (sorted(GOES_DIR.glob("*.csv")) if GOES_DIR.exists() else [])
    return tuple((a.name, a.stat().st_mtime) for a in archivos if a.exists())


@st.cache_data
def rango_igniciones(version):
    """Primera y última fecha del registro de igniciones, o None si no hay registro."""
    if not IGNICIONES_PATH.exists():
        return None
    inicio = pd.to_datetime(pd.read_csv(IGNICIONES_PATH, usecols=["inicio"])["inicio"])
    return inicio.min().date(), inicio.max().date()


@st.cache_data(show_spinner="Obteniendo clima...", ttl=3600)
def obtener_clima(_sectores_df, k_sim, usar_openmeteo, modo, t0, fuente_pronostico):
    # modo, t0 y fuente_pronostico forman parte de la clave de caché.
    config = {**CONFIG, "K_SIM": k_sim, "MODO": modo, "T0": t0, "FUENTE_PRONOSTICO_BACKTEST": fuente_pronostico}
    salida = io.StringIO()
    with contextlib.redirect_stdout(salida):
        clima_df, clima_obs_df, fuente = construir_clima_df(_sectores_df, config, usar_openmeteo=usar_openmeteo)
    return clima_df, clima_obs_df, fuente


@st.cache_data(show_spinner="Dibujando mapa de riesgo...")
def obtener_html_mapa_riesgo(_capa_riesgo, _sectores_df, clave):
    # clave = (modo, T0): identifica el escenario en la caché.
    return mapa_riesgo(_capa_riesgo, _sectores_df).get_root().render()


def _hora_texto(serie):
    return pd.to_datetime(serie).dt.strftime("%d-%m-%Y %H:%M").fillna("—")


def _minutos_texto(serie):
    return pd.to_numeric(serie, errors="coerce").map(lambda v: "—" if pd.isna(v) else f"{v:.0f}")


def tabla_cronologia(ign_ev):
    """Igniciones del período con sus horas, el origen del inicio y el resultado de la detección."""
    ev = ign_ev.sort_values("inicio")
    vacia = pd.Series(pd.NA, index=ev.index)

    fuente = ev.get("fuente_inicio", pd.Series("FIRMS", index=ev.index)).astype(str)
    origen = fuente.map(lambda f: "Solo GOES" if f == "GOES (sin FIRMS)"
                        else "GOES, antes que FIRMS" if f == "GOES" else "FIRMS")

    def estado(r):
        if not bool(r.get("ventana_completa", True)):
            return "Sin evaluar"
        if bool(r.get("detectada", False)):
            return "Detectada"
        if not bool(r.get("alcanzable", True)):
            return "Fuera de alcance"
        return "No detectada"

    return pd.DataFrame({
        "Ignición": ev["ignicion_id"],
        "Origen del inicio": origen,
        "Inicio usado": _hora_texto(ev["inicio"]),
        "Primera detección FIRMS": _hora_texto(ev.get("inicio_firms", vacia)),
        "Adelanto GOES (min)": _minutos_texto(ev.get("adelanto_goes_min", vacia).where(fuente == "GOES")),
        "Resultado": ev.apply(estado, axis=1),
        "Detección EcoAlert": _hora_texto(ev.get("hora_deteccion_ecoalert", vacia)),
        "Dron": ev.get("dron", vacia).fillna("—"),
        "Latencia (min)": _minutos_texto(ev.get("latencia_min", vacia)),
    })


def nueva_simulacion(res):
    st.session_state["res"] = res
    for clave in ("k_mapa", "k_panel"):
        st.session_state.pop(clave, None)


def mostrar_figura(fig):
    fig.update_layout(font=dict(family="Arial, Helvetica, sans-serif"))
    st.plotly_chart(fig, width="stretch")


def mover_k(clave, delta, k_max):
    st.session_state[clave] = min(max(st.session_state[clave] + delta, 0), k_max)


def selector_ciclo(clave, k_max, inicial=0):
    st.session_state.setdefault(clave, min(inicial, k_max))
    anterior, centro, siguiente = st.columns([1, 6, 1], vertical_alignment="bottom")
    anterior.button("← k anterior", key=f"{clave}_ant", on_click=mover_k, args=(clave, -1, k_max), width="stretch")
    siguiente.button("k siguiente →", key=f"{clave}_sig", on_click=mover_k, args=(clave, 1, k_max), width="stretch")
    centro.slider("Ciclo k", 0, k_max, key=clave)
    return st.session_state[clave]


BACKTEST_DIR = Path(CONFIG["OUTPUT_DIR"]) / "backtest"
AJUSTE_DIR = Path(CONFIG["OUTPUT_DIR"]) / "ajuste_pesos"


def _leer_csv(ruta):
    """CSV de resultados, o None si todavía no existe."""
    return pd.read_csv(ruta) if ruta.exists() else None


def _texto_p(p):
    return "< 0,001" if p < 0.001 else f"{p:.3f}".replace(".", ",")


def pagina_backtest():
    st.header("Backtest por temporada")
    st.caption(
        "Cada temporada se simula hora a hora (por defecto, de octubre a marzo) con el registro de "
        "igniciones, el pronóstico archivado para decidir y el reanálisis ERA5 para ejecutar. Las "
        "políticas se comparan sobre las mismas igniciones, el mismo clima y el mismo modelo de "
        "detección. La detección se mide desde la primera detección satelital, que es posterior a "
        "la ignición real."
    )
    resumen = _leer_csv(BACKTEST_DIR / "resumen.csv")
    if resumen is None:
        st.info(
            "Aún no hay resultados del backtest. Se generan con:\n\n"
            "`python -m ecoalert.backtest --temporadas 2023-2024 2024-2025`"
        )
    else:
        f1, f2, f3 = st.columns([3, 3, 2])
        temporadas = sorted(resumen["temporada"].unique())
        sel_temp = f1.multiselect("Temporadas", temporadas, default=temporadas)
        politicas = [p for p in NOMBRES_POLITICA if p in set(resumen["politica"])]
        sel_pol = f2.multiselect("Políticas", politicas, default=politicas, format_func=NOMBRES_POLITICA.get)
        flotas = sorted(resumen["drones"].unique())
        sel_flota = f3.selectbox("Drones", flotas, index=flotas.index(CONFIG["N_DRONES"])
                                 if CONFIG["N_DRONES"] in flotas else 0)
        r = resumen[resumen["temporada"].isin(sel_temp) & resumen["politica"].isin(sel_pol)]
        rf = r[r["drones"] == sel_flota]

        if rf.empty:
            st.warning("No hay resultados para esa selección.")
        else:
            izq, der = st.columns(2)
            with izq:
                mostrar_figura(grafico_deteccion_backtest(rf))
            with der:
                mostrar_figura(grafico_latencia_backtest(rf))

            tabla = pd.DataFrame({
                "Temporada": rf["temporada"],
                "Política": rf["politica"].map(NOMBRES_POLITICA),
                "Igniciones en celdas": rf["igniciones_en_celdas"],
                "Detección (%)": rf["deteccion_%"].round(1),
                "IC 95 % (%)": [f"{a:.0f}–{b:.0f}" for a, b in zip(rf["deteccion_IC95_inf_%"], rf["deteccion_IC95_sup_%"])],
                "Detectadas en 1 h (%)": rf["detectadas_1h_%"].round(1),
                "Latencia mediana (min)": rf["latencia_mediana_min"].round(0),
                "Primera visita (min)": rf["latencia_visita_acotada_min"].round(0),
                "Salidas": rf["salidas"],
                "Distancia (km)": rf["distancia_km"].round(0),
                "Canceladas por clima": rf["salidas_canceladas_clima"],
            }).sort_values(["Temporada", "Política"])
            st.dataframe(tabla, width="stretch", hide_index=True)

        comparacion = _leer_csv(BACKTEST_DIR / "comparacion.csv")
        if comparacion is not None:
            c = comparacion[comparacion["temporada"].isin(sel_temp) & (comparacion["drones"] == sel_flota)]
            if len(c):
                st.subheader("Comparación pareada con EcoAlert")
                st.caption(
                    "Para cada ignición, si la detectó EcoAlert, la otra política, ambas o ninguna. "
                    "La prueba exacta de McNemar usa solo las igniciones en que difieren: un valor p "
                    "menor que 0,05 indica que la diferencia no se explica por azar."
                )
                st.dataframe(pd.DataFrame({
                    "Temporada": c["temporada"],
                    "Comparada con": c["politica"].map(NOMBRES_POLITICA),
                    "Igniciones": c["igniciones"],
                    "Ambas": c["ambas"],
                    "Solo EcoAlert": c["solo_ecoalert"],
                    "Solo la otra": c["solo_politica"],
                    "Ninguna": c["ninguna"],
                    "Valor p": c["p_mcnemar"].map(_texto_p),
                }), width="stretch", hide_index=True)

        if r["drones"].nunique() > 1:
            st.subheader("Tamaño de la flota")
            mostrar_figura(grafico_deteccion_por_flota(r))

    st.subheader("Ajuste de pesos")
    rankings = sorted(AJUSTE_DIR.glob("ranking_*drones.csv")) if AJUSTE_DIR.exists() else []
    if not rankings:
        st.info(
            "Aún no hay resultados del ajuste. Se generan con:\n\n"
            "`python -m ecoalert.ajuste_pesos --procesos 4`"
        )
        return
    archivo = st.selectbox("Ranking", rankings, format_func=lambda a: a.stem.replace("ranking_", "").replace("_", " · "))
    ranking = pd.read_csv(archivo)
    st.caption(
        "Temporadas de ajuste 2021-2022 y 2022-2023. Criterio: minutos promedio hasta la primera "
        "visita a la celda de cada ignición, con las no visitadas en 6 h contadas como 6 h. La "
        "diferencia con los pesos actuales es pareada por ignición; si su IC 95 % incluye el 0, la "
        "mejora no se distingue del ruido."
    )
    izq, der = st.columns([3, 2])
    with izq:
        mostrar_figura(grafico_ajuste_pesos(ranking))
    with der:
        columnas = {
            "peso_riesgo_hist": "Histórico", "peso_riesgo_clima": "Clima", "peso_age": "Tiempo sin monitoreo",
            "latencia_visita_acotada_min": "Primera visita (min)", "deteccion_%": "Detección (%)",
        }
        t = ranking[list(columnas)].rename(columns=columnas).round(2)
        if "dif_vs_actual_min" in ranking:
            t["Diferencia vs. actual (min)"] = [
                f"{d:+.0f} ({a:+.0f} a {b:+.0f})" if pd.notna(d) else "—"
                for d, a, b in zip(ranking["dif_vs_actual_min"], ranking["dif_IC95_inf_min"], ranking["dif_IC95_sup_min"])
            ]
        t.insert(0, "", ranking["actual"].map({True: "Actual", False: ""}))
        st.dataframe(t, width="stretch", hide_index=True, height=440)

    confirmacion = archivo.parent / archivo.name.replace("ranking_greedy", "confirmacion_ecoalert")
    if confirmacion.exists() and confirmacion != archivo:
        st.markdown("**Confirmación con EcoAlert (MILP)**")
        conf = pd.read_csv(confirmacion)
        t = conf[list(columnas)].rename(columns=columnas).round(2)
        if "dif_vs_actual_min" in conf:
            t["Diferencia vs. actual (min)"] = [
                f"{d:+.0f} ({a:+.0f} a {b:+.0f})" if pd.notna(d) else "—"
                for d, a, b in zip(conf["dif_vs_actual_min"], conf["dif_IC95_inf_min"], conf["dif_IC95_sup_min"])
            ]
        t.insert(0, "", conf["actual"].map({True: "Actual", False: ""}))
        st.dataframe(t, width="stretch", hide_index=True)


vista = st.sidebar.radio("Vista", ["Simulación", "Backtest por temporada"])
if vista == "Backtest por temporada":
    pagina_backtest()
    st.stop()

# Decisiones fijas del modelo (ver config.py): grilla con rutas, igniciones de FIRMS ajustadas con
# GOES-East, pronóstico archivado de Open-Meteo en backtest y pesos de prioridad.
REPRESENTACION = "grilla"
USAR_GOES = CONFIG["USAR_GOES"]


def _num(x):
    return f"{x:.2f}".replace(".", ",")


with st.sidebar:
    st.header("Simulación")

    modo_txt = st.radio("Modo", ["Operación (pronóstico actual)", "Backtest (período pasado)"])
    modo = "backtest" if modo_txt.startswith("Backtest") else "operacion"
    t0 = None
    if modo == "backtest":
        rango = rango_igniciones(version_datos())
        if rango:
            fecha_t0 = st.date_input(
                "Fecha de inicio (T0)",
                min(max(datetime.date(2024, 2, 1), rango[0]), rango[1]),
                min_value=rango[0],
                max_value=rango[1],
                help=f"Período con registro de incendios: {rango[0]:%d-%m-%Y} a {rango[1]:%d-%m-%Y}.",
            )
        else:
            fecha_t0 = st.date_input("Fecha de inicio (T0)", datetime.date(2024, 2, 1))
        hora_t0 = st.number_input("Hora de inicio", 0, 23, 0)
        t0 = f"{fecha_t0:%Y-%m-%d} {int(hora_t0):02d}:00"

    politica = st.selectbox(
        "Política de despacho", list(POLITICAS), format_func=POLITICAS.get,
        help="EcoAlert resuelve el MILP de horizonte rodante. Greedy usa la misma prioridad y las "
             "mismas rutas, pero cada dron toma en orden la mejor ruta factible, sin optimizar ni "
             "anticipar. Rotación recorre primero las celdas con más tiempo sin monitoreo, sin usar "
             "el riesgo ni el clima.",
    )
    n_drones = st.slider(
        "Número de drones", 4, 24, CONFIG["N_DRONES"],
        help="Los drones se reparten en las cuatro estaciones repitiendo el orden de la flota base "
             "de 6 (tres tipos). Cada estación tiene un puesto de carga por dron.",
    )
    k_sim = st.slider("Ciclos (horas operacionales)", 6, 72, CONFIG["K_SIM"])

    st.caption(
        f"Prioridad de cada celda: riesgo histórico {_num(CONFIG['PESO_RIESGO_HIST'])}, "
        f"riesgo climático {_num(CONFIG['PESO_RIESGO_CLIMA'])} y tiempo sin monitoreo "
        f"{_num(CONFIG['PESO_AGE'])}. Celdas de 6 km; cada salida recorre una ruta de varias celdas."
    )

    ejecutar = st.button("Ejecutar simulación", type="primary", width="stretch")

    if os.path.exists(SIMULACION_PATH):
        if st.button("Cargar última simulación", width="stretch"):
            nueva_simulacion(cargar_simulacion())

if ejecutar:
    escenario = obtener_escenario(modo, t0, USAR_GOES, datos=version_datos(), representacion=REPRESENTACION,
                                  n_drones=n_drones)
    clima_df, clima_obs_df, fuente_clima = obtener_clima(
        escenario["sectores_df"], k_sim, True, modo, t0, CONFIG["FUENTE_PRONOSTICO_BACKTEST"]
    )

    config = {
        **CONFIG,
        "MODO": modo,
        "T0": t0,
        "K_SIM": k_sim,
        "USAR_GOES": USAR_GOES,
        "REPRESENTACION": REPRESENTACION,
        "POLITICA": politica,
        "N_DRONES": n_drones,
    }

    barra = st.progress(0.0, text="Resolviendo ciclo 0...")

    def progreso(i, n):
        barra.progress(i / n, text=f"Resolviendo ciclo {i} de {n}")

    salida_sim = simular_horizonte_rodante(config, escenario, clima_df, clima_obs_df, progreso=progreso)
    barra.empty()

    res = consolidar_resultados(salida_sim, escenario, clima_df, clima_obs_df, fuente_clima, config)
    guardar_simulacion(res)
    nueva_simulacion(res)

res = st.session_state.get("res")

if res is None:
    st.info("Configura los parámetros en la barra lateral y presiona **Ejecutar simulación**.")
    st.stop()

snapshots = res["snapshots"]
metricas_df = res["metricas_df"]
k_max = len(snapshots) - 1

st.caption(
    f"Modo {res['config']['MODO']} · "
    f"{'grilla con rutas' if res['config'].get('REPRESENTACION') == 'grilla' else 'sectores'} · "
    f"{POLITICAS.get(res['config'].get('POLITICA', 'ecoalert'))} · "
    f"{res['config'].get('N_DRONES', CONFIG['N_DRONES'])} drones · "
    f"{len(snapshots)} ciclos · "
    f"{snapshots[0]['datetime']} → {snapshots[-1]['datetime']}"
)
st.caption(
    f"Clima: {res['fuente_clima']} · Igniciones: {res['fuente_igniciones']} · "
    f"Riesgo histórico: {res['fuente_riesgo']}"
)
for advertencia in res.get("advertencias", []):
    st.warning(advertencia)

ign_ev = res["igniciones_eval_df"]
if "fuente_inicio" in ign_ev and ign_ev["fuente_inicio"].astype(str).str.startswith("GOES").any():
    adelantadas = ign_ev[ign_ev["fuente_inicio"] == "GOES"]
    solo_goes = ign_ev[ign_ev["fuente_inicio"] == "GOES (sin FIRMS)"]
    texto = f"Igniciones del período: {len(ign_ev)}, de ellas {len(solo_goes)} detectadas solo por GOES."
    if len(adelantadas):
        texto += (
            f" GOES adelantó el inicio de {len(adelantadas)} detectadas por FIRMS "
            f"(mediana {adelantadas['adelanto_goes_min'].median():.0f} min)."
        )
    st.caption(texto)

# Métricas de resultado sobre igniciones
mr = res["metricas_resultado_df"].iloc[0]
r1, r2, r3, r4, r5 = st.columns(5)
r1.metric("Igniciones evaluadas", int(mr["igniciones_evaluadas"]))
r2.metric("Alcanzabilidad", f"{mr['alcanzabilidad']:.0%}" if pd.notna(mr["alcanzabilidad"]) else "—")
r3.metric(
    "Tasa de detección",
    f"{mr['tasa_deteccion']:.0%}" if pd.notna(mr["tasa_deteccion"]) else "—",
    help=(f"IC 95 %: {mr['ic95_inf']:.0%}–{mr['ic95_sup']:.0%}" if pd.notna(mr["ic95_inf"]) else None),
)
r4.metric("Latencia mediana", f"{mr['latencia_mediana_min']:.0f} min" if pd.notna(mr["latencia_mediana_min"]) else "—")
r5.metric(
    "Detectadas en la primera hora",
    f"{mr['deteccion_primera_hora']:.0%}" if pd.notna(mr["deteccion_primera_hora"]) else "—",
    help="Porcentaje de las igniciones evaluadas que un dron detectó a menos de 60 minutos de su inicio.",
)

# Métricas de proceso
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Cobertura de riesgo (prom.)", f"{metricas_df['cobertura_riesgo_ref'].mean():.0%}")
c2.metric("Vuelos de monitoreo", int(metricas_df["vuelos"].sum()))
c3.metric("Cancelados por clima", int(metricas_df["vuelos_cancelados_clima"].sum()))
c4.metric("Batería mínima", f"{metricas_df['bateria_minima'].min():.0f}%")
c5.metric("Detecciones", int(metricas_df["detecciones"].sum()))

tab_mapa, tab_panel, tab_metricas, tab_riesgo, tab_datos = st.tabs(
    ["Mapa operativo", "Panel técnico", "Métricas", "Mapa de riesgo", "Datos"]
)

with tab_mapa:
    k = selector_ciclo("k_mapa", k_max)
    mostrar_traces_drones = st.checkbox("Mostrar rutas/acciones de drones", value=True)
    st.caption(f"Hora operacional: {snapshots[k]['datetime']}")
    mostrar_figura(
        visualizar_ciclo_mapa(
            snapshots,
            k=k,
            mostrar_traces_drones=mostrar_traces_drones,
            mostrar_flechas_rutas=True,
            igniciones_df=ign_ev,
            ventana_deteccion_h=res["config"]["VENTANA_DETECCION_H"],
            duracion_ciclo_min=res["config"]["DELTA_MIN"],
        )
    )

    st.subheader("Cronología de igniciones")
    st.caption(
        "Inicio usado en la simulación, primera detección de FIRMS y detección por los drones. "
        "La hora real de ignición es anterior a la primera detección satelital. Las igniciones "
        "sin evaluar son las que empezaron tan cerca del final de la simulación que su ventana "
        f"de detección ({res['config']['VENTANA_DETECCION_H']} h) no alcanzó a cerrarse."
    )
    st.dataframe(tabla_cronologia(ign_ev), width="stretch", hide_index=True)

with tab_panel:
    st.write(
        "Este panel se mantiene separado del mapa. "
        "Permite auditar si la prioridad proviene del riesgo histórico, del clima o del tiempo sin monitoreo."
    )
    k_panel = selector_ciclo("k_panel", k_max, inicial=24)
    st.caption(f"Hora operacional: {snapshots[k_panel]['datetime']}")
    mostrar_figura(visualizar_panel_operativo(snapshots, k=k_panel))

with tab_metricas:
    mostrar_figura(visualizar_metricas_operativas(metricas_df))
    mostrar_figura(visualizar_recursos_vuelo(metricas_df))

with tab_riesgo:
    if st.toggle("Mostrar mapa de amenaza (SENAPRED, datos CONAF 2014-2019)"):
        st.iframe(
            obtener_html_mapa_riesgo(
                obtener_escenario(
                    res["config"]["MODO"], res["config"]["T0"], res["config"].get("USAR_GOES", False),
                    datos=version_datos(), representacion=res["config"].get("REPRESENTACION", "sectores"),
                    n_drones=res["config"].get("N_DRONES", CONFIG["N_DRONES"]),
                )["capa_riesgo"],
                res["sectores_df"],
                (res["config"]["MODO"], res["config"]["T0"]),
            ),
            height=650,
        )

with tab_datos:
    nombre = st.selectbox("Tabla", list(TABLAS))
    clave, archivo = TABLAS[nombre]
    df = res[clave]
    st.dataframe(df, width="stretch")
    st.download_button("Descargar CSV", df.to_csv(index=False).encode("utf-8"), file_name=archivo, mime="text/csv")

    if st.button("Exportar todos los CSV a la carpeta de resultados"):
        st.success(f"Exportación completada en: {exportar_resultados(res)}")
