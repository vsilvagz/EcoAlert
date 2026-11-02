# Punto de entrada de la app Streamlit: barra lateral, pestañas y orquestación de la simulación.

import contextlib
import datetime
import io
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from ecoalert.config import CONFIG
from ecoalert.clima import construir_clima_df
from ecoalert.simulacion import construir_escenario, simular_horizonte_rodante
from ecoalert.resultados import (
    SIMULACION_PATH,
    cargar_simulacion,
    consolidar_resultados,
    exportar_resultados,
    guardar_simulacion,
)
from ecoalert.graficos import (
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
    "Estado de sectores por ciclo": ("sectores_estado_df", "estado_sectores_por_k.csv"),
    "Detecciones por ciclo": ("eventos_df", "eventos_simulados.csv"),
    "Igniciones evaluadas": ("igniciones_eval_df", "igniciones_evaluadas.csv"),
    "Salidas ejecutadas": ("salidas_df", "salidas_ejecutadas.csv"),
    "Métricas de resultado": ("metricas_resultado_df", "metricas_resultado.csv"),
    "Métricas operativas": ("metricas_df", "metricas_operativas.csv"),
    "Sectores con riesgo CONAF": ("sectores_df", "sectores_con_riesgo_conaf.csv"),
    "Estaciones de carga": ("hubs_df", "estaciones_carga.csv"),
    "Flota simulada": ("drones_df", "drones_simulados.csv"),
    "Pronóstico climático usado": ("clima_df", "clima_pronostico_usado.csv"),
    "Clima observado usado": ("clima_obs_df", "clima_observado_usado.csv"),
    "Riesgo histórico CONAF por comuna": ("conaf_riesgo_df", "riesgo_historico_conaf_por_comuna.csv"),
}


@st.cache_data(show_spinner="Construyendo escenario: riesgo, sectores y estaciones de carga...")
def obtener_escenario(modo, t0):
    return construir_escenario({**CONFIG, "MODO": modo, "T0": t0})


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


with st.sidebar:
    st.header("Simulación")

    modo_txt = st.radio("Modo", ["Operación (pronóstico actual)", "Backtest (período pasado)"])
    modo = "backtest" if modo_txt.startswith("Backtest") else "operacion"
    t0 = None
    fuente_pronostico = CONFIG["FUENTE_PRONOSTICO_BACKTEST"]
    if modo == "backtest":
        fecha_t0 = st.date_input("Fecha de inicio (T0)", datetime.date(2024, 2, 1))
        hora_t0 = st.number_input("Hora de inicio", 0, 23, 0)
        t0 = f"{fecha_t0:%Y-%m-%d} {int(hora_t0):02d}:00"
        fuente_pronostico = st.selectbox(
            "Pronóstico que usa la política",
            ["historical_forecast", "previous_day1"],
            help="historical_forecast: primeras horas de cada corrida archivada. "
                 "previous_day1: pronóstico emitido 24 h antes.",
        )

    k_sim = st.slider("Ciclos (horas operacionales)", 6, 72, CONFIG["K_SIM"])
    fuente = st.radio("Fuente climática", ["Open-Meteo", "Simulada (contingencia)"])

    st.subheader("Pesos de prioridad")
    peso_hist = st.slider("Riesgo histórico CONAF", 0.0, 1.0, CONFIG["PESO_RIESGO_HIST"], 0.01)
    peso_clima = st.slider("Riesgo climático", 0.0, 1.0, CONFIG["PESO_RIESGO_CLIMA"], 0.01)
    peso_age = st.slider("Tiempo sin monitoreo", 0.0, 1.0, CONFIG["PESO_AGE"], 0.01)
    peso_vuln = st.slider("Vulnerabilidad", 0.0, 1.0, CONFIG["PESO_VULNERABILIDAD"], 0.01)
    st.caption(f"Suma de pesos: {peso_hist + peso_clima + peso_age + peso_vuln:.2f}")

    ejecutar = st.button("Ejecutar simulación", type="primary", width="stretch")

    if os.path.exists(SIMULACION_PATH):
        if st.button("Cargar última simulación", width="stretch"):
            nueva_simulacion(cargar_simulacion())

if ejecutar:
    escenario = obtener_escenario(modo, t0)
    clima_df, clima_obs_df, fuente_clima = obtener_clima(
        escenario["sectores_df"], k_sim, fuente.startswith("Open-Meteo"), modo, t0, fuente_pronostico
    )

    config = {
        **CONFIG,
        "MODO": modo,
        "T0": t0,
        "FUENTE_PRONOSTICO_BACKTEST": fuente_pronostico,
        "K_SIM": k_sim,
        "PESO_RIESGO_HIST": peso_hist,
        "PESO_RIESGO_CLIMA": peso_clima,
        "PESO_AGE": peso_age,
        "PESO_VULNERABILIDAD": peso_vuln,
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
    f"Modo {res['config']['MODO']} · {len(snapshots)} ciclos · "
    f"{snapshots[0]['datetime']} → {snapshots[-1]['datetime']}"
)
st.caption(
    f"Clima: {res['fuente_clima']} · Igniciones: {res['fuente_igniciones']} · "
    f"Sectores y riesgo: {res['fuente_riesgo']}"
)
for advertencia in res.get("advertencias", []):
    st.warning(advertencia)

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
    "Antes que la detección registrada",
    f"{mr['pct_antes_que_conaf']:.0%}" if pd.notna(mr["pct_antes_que_conaf"]) else "—",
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
        )
    )

with tab_panel:
    st.write(
        "Este panel se mantiene separado del mapa. "
        "Permite auditar si la prioridad proviene del histórico CONAF, del clima o del tiempo sin monitoreo."
    )
    k_panel = selector_ciclo("k_panel", k_max, inicial=24)
    st.caption(f"Hora operacional: {snapshots[k_panel]['datetime']}")
    mostrar_figura(visualizar_panel_operativo(snapshots, k=k_panel))

with tab_metricas:
    mostrar_figura(visualizar_metricas_operativas(metricas_df))
    mostrar_figura(visualizar_recursos_vuelo(metricas_df))

with tab_riesgo:
    if st.toggle("Mostrar mapa de riesgo (amenaza CONAF/SENAPRED)"):
        st.iframe(
            obtener_html_mapa_riesgo(
                obtener_escenario(res["config"]["MODO"], res["config"]["T0"])["capa_riesgo"],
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
