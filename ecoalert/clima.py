# Clima horario por sector y riesgo climático.
# En operación, la política y el simulador usan el pronóstico actual de Open-Meteo.
# En backtest, la política usa un pronóstico archivado y el simulador el reanálisis ERA5.

import numpy as np
import pandas as pd
import requests

from ecoalert.config import obtener_t0

VARIABLES_HORARIAS = [
    "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "precipitation", "surface_pressure",
]
COLUMNAS_CLIMA = ["temperatura", "humedad", "viento", "precipitacion", "presion"]
URL_HISTORICAL_FORECAST = "https://historical-forecast-api.open-meteo.com/v1/forecast"
URL_PREVIOUS_RUNS = "https://previous-runs-api.open-meteo.com/v1/forecast"
URL_ERA5 = "https://archive-api.open-meteo.com/v1/archive"
# Modelo que se pide a cada API. Sin indicarlo, la API de archivo usa "best match", que combina
# IFS HRES, ERA5 y ERA5-Land, y para estas fechas entrega la misma serie IFS HRES que la API de
# pronóstico archivado: el clima observado quedaría igual al pronóstico. Por eso se pide ERA5.
MODELO_POR_URL = {URL_ERA5: "era5"}


def _clima_df_desde_hourly(hourly, sector):
    times = hourly.get("time", [])
    n = len(times)

    return pd.DataFrame({
        "datetime": pd.to_datetime(times),
        "sector_id": sector["sector_id"],
        "temperatura": hourly.get("temperature_2m", [np.nan] * n),
        "humedad": hourly.get("relative_humidity_2m", [np.nan] * n),
        "viento": hourly.get("wind_speed_10m", [np.nan] * n),
        "precipitacion": hourly.get("precipitation", [0] * n),
        "presion": hourly.get("surface_pressure", [np.nan] * n),
    })


def descargar_clima_openmeteo_forecast_sector(sector, forecast_days, timezone):
    """
    Consulta pronóstico horario desde Open-Meteo Forecast API para un sector.
    El resultado se utiliza como horizonte climático de planificación.
    """

    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": sector["lat"],
        "longitude": sector["lon"],
        "forecast_days": forecast_days,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation,surface_pressure",
        "timezone": timezone
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    js = response.json()
    return _clima_df_desde_hourly(js["hourly"], sector)


def generar_clima_simulado(sectores_df, config, seed=11):
    """
    Serie climática sintética de contingencia.

    Permite mantener ejecutable la simulación si la consulta externa de clima no
    está disponible. No reemplaza la fuente principal de pronóstico, pero conserva
    la estructura horaria requerida por el modelo.
    """

    rng = np.random.default_rng(seed)

    n_horas = config["K_SIM"] + config["HORIZON"] + 4
    start = obtener_t0(config)
    times = pd.date_range(start=start, periods=n_horas, freq="h")

    rows = []

    for _, s in sectores_df.iterrows():
        base_temp = rng.uniform(17, 25)
        base_hum = rng.uniform(45, 75)
        base_wind = rng.uniform(6, 18)

        for dt in times:
            hour = dt.hour

            temp = base_temp + 7 * np.sin((hour - 8) / 24 * 2 * np.pi) + rng.normal(0, 1.0)
            hum = base_hum - 14 * np.sin((hour - 8) / 24 * 2 * np.pi) + rng.normal(0, 4)
            wind = base_wind + 5 * np.sin((hour - 12) / 24 * 2 * np.pi) + rng.normal(0, 2)
            precip = max(0, rng.normal(0.12, 0.35))
            presion = 1015 + rng.normal(0, 3)

            rows.append({
                "datetime": dt,
                "sector_id": s["sector_id"],
                "temperatura": float(np.clip(temp, 5, 42)),
                "humedad": float(np.clip(hum, 10, 100)),
                "viento": float(np.clip(wind, 0, 55)),
                "precipitacion": float(np.clip(precip, 0, 8)),
                "presion": float(np.clip(presion, 980, 1035)),
            })

    clima = pd.DataFrame(rows)
    clima.attrs["sintetico"] = True
    return clima


def cargar_clima(sectores_df, config, usar_openmeteo=True):
    """
    Carga pronóstico horario para todos los sectores. Se filtran las horas
    anteriores al momento de ejecución para trabajar con un horizonte operacional
    desde la hora actual en adelante.
    """

    if usar_openmeteo:
        try:
            dfs = []

            for _, sector in sectores_df.iterrows():
                df_s = descargar_clima_openmeteo_forecast_sector(
                    sector,
                    config["FORECAST_DAYS"],
                    config["TIMEZONE"]
                )

                dfs.append(df_s)

            clima = pd.concat(dfs, ignore_index=True)
            clima = clima.sort_values(["datetime", "sector_id"]).reset_index(drop=True)

            # Desde T0 (en operación, la hora actual) en adelante.
            clima = clima[clima["datetime"] >= obtener_t0(config)].copy()
            clima = clima.sort_values(["datetime", "sector_id"]).reset_index(drop=True)

            print("Datos climáticos cargados desde Open-Meteo Forecast API.")
            print("Inicio del horizonte climático:", clima["datetime"].min())
            print("Fin del horizonte climático:", clima["datetime"].max())

            return clima

        except Exception as e:
            print("No fue posible consultar Open-Meteo Forecast API.")
            print("Se usará una serie climática sintética reproducible.")
            print("Detalle:", e)

    return generar_clima_simulado(sectores_df, config, seed=config["SEED"])


def descargar_openmeteo_periodo(url, sector, inicio, fin, timezone, sufijo=""):
    """Serie horaria de un sector entre dos fechas desde una API de archivo de Open-Meteo."""
    params = {
        "latitude": sector["lat"],
        "longitude": sector["lon"],
        "start_date": pd.Timestamp(inicio).strftime("%Y-%m-%d"),
        "end_date": pd.Timestamp(fin).strftime("%Y-%m-%d"),
        "hourly": ",".join(v + sufijo for v in VARIABLES_HORARIAS),
        "timezone": timezone,
    }
    if url in MODELO_POR_URL:
        params["models"] = MODELO_POR_URL[url]
    response = requests.get(url, params=params, timeout=60)
    if 400 <= response.status_code < 500 and response.status_code != 429:
        # Error en la consulta (no de conexión ni de límite): se informa el motivo que da la API.
        try:
            motivo = response.json().get("reason", response.text)
        except ValueError:
            motivo = response.text
        raise ValueError(f"Open-Meteo rechazó la consulta ({response.status_code}): {motivo}")
    response.raise_for_status()
    hourly = response.json()["hourly"]
    if sufijo:
        hourly = {k.replace(sufijo, ""): v for k, v in hourly.items()}
    return _clima_df_desde_hourly(hourly, sector)


def recortar_y_completar(df, t0, fin):
    """Deja el período [t0, fin) e interpola huecos aislados por sector."""
    df = df[(df["datetime"] >= t0) & (df["datetime"] < fin)].copy()
    df = df.sort_values(["sector_id", "datetime"])
    df[COLUMNAS_CLIMA] = df.groupby("sector_id")[COLUMNAS_CLIMA].transform(
        lambda s: s.interpolate(limit_direction="both")
    )
    return df.sort_values(["datetime", "sector_id"]).reset_index(drop=True)


def cargar_clima_punto_en_el_tiempo(sectores_df, config, usar_openmeteo=True):
    """Devuelve (pronóstico que usa la política, clima observado que usa el simulador, fuente)."""
    t0 = obtener_t0(config)
    fin = t0 + pd.Timedelta(hours=config["K_SIM"] + config["HORIZON"])

    if config["MODO"] != "backtest":
        pron = cargar_clima(sectores_df, config, usar_openmeteo=usar_openmeteo)
        if pron.attrs.get("sintetico"):
            return pron, pron.copy(), "operación: serie sintética (sin pronóstico de Open-Meteo)"
        return pron, pron.copy(), "operación: pronóstico actual de Open-Meteo (el simulador usa el mismo pronóstico)"

    if usar_openmeteo:
        try:
            if config["FUENTE_PRONOSTICO_BACKTEST"] == "previous_day1":
                url_pron, sufijo = URL_PREVIOUS_RUNS, "_previous_day1"
            else:
                url_pron, sufijo = URL_HISTORICAL_FORECAST, ""
            pron = pd.concat(
                [descargar_openmeteo_periodo(url_pron, s, t0, fin, config["TIMEZONE"], sufijo)
                 for _, s in sectores_df.iterrows()],
                ignore_index=True,
            )
            obs = pd.concat(
                [descargar_openmeteo_periodo(URL_ERA5, s, t0, fin, config["TIMEZONE"])
                 for _, s in sectores_df.iterrows()],
                ignore_index=True,
            )
            fuente = f"backtest: pronóstico {config['FUENTE_PRONOSTICO_BACKTEST']}, observado ERA5"
            return recortar_y_completar(pron, t0, fin), recortar_y_completar(obs, t0, fin), fuente
        except Exception as e:
            print("No fue posible descargar el clima histórico desde Open-Meteo.")
            print("Detalle:", e)

    sint = generar_clima_simulado(sectores_df, config, seed=config["SEED"])
    return sint, sint.copy(), "backtest: serie sintética (sin datos históricos)"


def normalizar_clip(x, xmin, xmax):
    """Normaliza a [0,1] con recorte. Evita valores negativos o mayores a 1."""
    return np.clip((x - xmin) / (xmax - xmin), 0, 1)


def calcular_riesgo_climatico(clima_df):
    """
    Riesgo climático horario por sector.

    Criterio:
    - mayor temperatura aumenta riesgo;
    - menor humedad aumenta riesgo;
    - mayor viento aumenta riesgo;
    - precipitación reduce riesgo;
    - condiciones secas + viento generan un término de interacción.

    Los rangos son heurísticos:
    no buscan reemplazar índices oficiales, sino construir una señal
    operacional razonable para priorizar vigilancia preventiva.
    """
    df = clima_df.copy()

    df["temp_norm"] = normalizar_clip(df["temperatura"], 12, 34)
    df["humedad_baja_norm"] = normalizar_clip(100 - df["humedad"], 25, 80)
    df["viento_norm"] = normalizar_clip(df["viento"], 5, 45)
    df["precip_norm"] = normalizar_clip(df["precipitacion"], 0, 4)

    # Interacción: viento sobre vegetación/ambiente seco.
    df["seco_viento_norm"] = (
        df["humedad_baja_norm"]
        * (0.55 * df["viento_norm"] + 0.45 * df["temp_norm"])
    ).clip(0, 1)

    riesgo = (
        0.25 * df["temp_norm"]
        + 0.30 * df["humedad_baja_norm"]
        + 0.25 * df["viento_norm"]
        + 0.20 * df["seco_viento_norm"]
        - 0.30 * df["precip_norm"]
    )

    df["riesgo_climatico"] = riesgo.clip(0, 1)

    return df


def _agregar_riesgo(clima, sectores_df):
    clima = calcular_riesgo_climatico(clima)
    return clima.merge(
        sectores_df[["sector_id", "riesgo_hist", "vulnerabilidad", "nombre", "comuna"]],
        on="sector_id",
        how="left"
    )


def _puntos_clima(sectores_df):
    """Un punto por grupo de celdas que comparten serie climática (centro del grupo)."""
    puntos = sectores_df.groupby("punto_clima", as_index=False).agg(lat=("lat", "mean"), lon=("lon", "mean"))
    return puntos.rename(columns={"punto_clima": "sector_id"})


def _expandir_a_celdas(clima_puntos, sectores_df):
    mapa = sectores_df[["sector_id", "punto_clima"]]
    return (
        mapa.merge(clima_puntos.rename(columns={"sector_id": "punto_clima"}), on="punto_clima")
        .drop(columns="punto_clima")
        .sort_values(["datetime", "sector_id"])
        .reset_index(drop=True)
    )


def construir_clima_df(sectores_df, config, usar_openmeteo=True):
    """Devuelve (pronóstico, clima observado, fuente), ambos con riesgo climático por sector y hora."""
    if "punto_clima" in sectores_df.columns and sectores_df["punto_clima"].notna().all():
        # Grilla: el clima se consulta por grupo de celdas (resolución similar a la de los modelos
        # de Open-Meteo) y se replica en las celdas del grupo.
        puntos = _puntos_clima(sectores_df)
        clima_p, obs_p, fuente = cargar_clima_punto_en_el_tiempo(puntos, config, usar_openmeteo)
        clima_df, clima_obs_df = _expandir_a_celdas(clima_p, sectores_df), _expandir_a_celdas(obs_p, sectores_df)
        clima_df.attrs = clima_p.attrs
    else:
        clima_df, clima_obs_df, fuente = cargar_clima_punto_en_el_tiempo(sectores_df, config, usar_openmeteo)

    # Verificación de horizonte disponible, para el pronóstico y el observado.
    horas_necesarias = config["K_SIM"] + config["HORIZON"]
    horas_disponibles = min(clima_df["datetime"].nunique(), clima_obs_df["datetime"].nunique())

    if horas_disponibles < horas_necesarias:
        print("La serie climática disponible no cubre todo el horizonte requerido.")
        print("Horas disponibles:", horas_disponibles, "| horas necesarias:", horas_necesarias)
        print("Se usará una serie climática sintética reproducible.")
        clima_df = generar_clima_simulado(sectores_df, config, seed=config["SEED"] + 99)
        clima_obs_df = clima_df.copy()
        fuente = "serie sintética (horizonte insuficiente)"

    return _agregar_riesgo(clima_df, sectores_df), _agregar_riesgo(clima_obs_df, sectores_df), fuente
