# Estaciones de carga fijas y flota de drones simulada.

import numpy as np
import pandas as pd

from ecoalert.config import CONFIG
from ecoalert.red import distancia_km

# Coordenadas fijas de las estaciones de carga, ubicadas manualmente (sin optimizar su localización).
ESTACIONES_FIJAS = [
    {"hub_id": "H1", "nombre": "Estación interior norte",
     "zona_operacional": "Quillota, La Cruz, La Calera y Nogales",
     "lat": -32.829149, "lon": -71.240666},
    {"hub_id": "H2", "nombre": "Estación Valparaíso-Viña del Mar",
     "zona_operacional": "Valparaíso y Viña del Mar",
     "lat": -33.080619, "lon": -71.568998},
    {"hub_id": "H3", "nombre": "Estación Quilpué-Villa Alemana",
     "zona_operacional": "Quilpué, Villa Alemana y Limache",
     "lat": -33.051834, "lon": -71.353891},
    {"hub_id": "H4", "nombre": "Estación costa norte",
     "zona_operacional": "Concón, Quintero y Puchuncaví",
     "lat": -32.857420, "lon": -71.487989},
]


def definir_estaciones_carga(sectores_df, estaciones=ESTACIONES_FIJAS, config=CONFIG):
    """
    Devuelve (sectores con su estación más cercana, tabla de estaciones).

    La estación asociada es referencial: el solver permite que cualquier dron vuele a
    cualquier sector factible desde su estación base.
    """
    hubs_df = pd.DataFrame(estaciones)
    hubs_df["capacidad"] = 2
    hubs_df["carga_por_hora"] = config.get("CARGA_POR_HORA_DEFAULT", 38.0)

    sectores_out = sectores_df.copy()
    dist = np.column_stack([
        distancia_km(sectores_out["lat"].values, sectores_out["lon"].values, h["lat"], h["lon"])
        for h in estaciones
    ])
    sectores_out["hub_asociado"] = [estaciones[i]["hub_id"] for i in dist.argmin(axis=1)]
    sectores_out["dist_hub_asociado_km"] = dist.min(axis=1).round(2)
    return sectores_out, hubs_df


# Tipos de dron de la flota base, en el orden en que se asignan a las estaciones. Con N_DRONES = 6
# se obtiene la flota base; con más drones, el dron i repite el tipo y la estación del dron
# i mod 6, de modo que la flota crece en el mismo orden en todas las estaciones.
FLOTA_BASE = [
    # H1: interior norte (Quillota-La Cruz)
    {"tipo": "Estándar", "velocidad_kmh": 45, "autonomia_min": 50, "bateria_inicial": 90,
     "consumo_base_por_km": 1.05, "hub_base": "H1"},
    # H2: Valparaíso-Viña del Mar
    {"tipo": "Estándar", "velocidad_kmh": 45, "autonomia_min": 50, "bateria_inicial": 86,
     "consumo_base_por_km": 1.05, "hub_base": "H2"},
    {"tipo": "Mayor autonomía", "velocidad_kmh": 54, "autonomia_min": 65, "bateria_inicial": 78,
     "consumo_base_por_km": 0.88, "hub_base": "H2"},
    # H3: Quilpué-Villa Alemana
    {"tipo": "Mayor autonomía", "velocidad_kmh": 54, "autonomia_min": 65, "bateria_inicial": 84,
     "consumo_base_por_km": 0.88, "hub_base": "H3"},
    # H4: costa norte (Concón-Quintero)
    {"tipo": "Rápido", "velocidad_kmh": 62, "autonomia_min": 55, "bateria_inicial": 88,
     "consumo_base_por_km": 1.18, "hub_base": "H4"},
    {"tipo": "Rápido", "velocidad_kmh": 62, "autonomia_min": 55, "bateria_inicial": 76,
     "consumo_base_por_km": 1.18, "hub_base": "H4"},
]


def definir_flota(hubs_df, n_drones=None, config=CONFIG):
    """
    Flota de n_drones (por defecto, CONFIG["N_DRONES"]) de tres tipos, repartidos en las cuatro
    estaciones según FLOTA_BASE. Ajusta en hubs_df la capacidad de carga de cada estación para
    que todos sus drones puedan cargar a la vez (como mínimo, 2 puestos).
    """
    n = int(n_drones if n_drones is not None else config["N_DRONES"])
    if n < len(hubs_df):
        raise ValueError(f"Se necesitan al menos {len(hubs_df)} drones, uno por estación.")
    drones_df = pd.DataFrame([
        {"drone_id": f"D{i + 1}", **FLOTA_BASE[i % len(FLOTA_BASE)], "bateria_max": 100, "bateria_min": 12}
        for i in range(n)
    ])
    columnas = ["drone_id", "tipo", "velocidad_kmh", "autonomia_min", "bateria_max", "bateria_min",
                "bateria_inicial", "consumo_base_por_km", "hub_base"]
    drones_df = drones_df[columnas]

    assert set(drones_df["hub_base"]) <= set(hubs_df["hub_id"]), "Hay drones asignados a estaciones no definidas."
    assert set(hubs_df["hub_id"]) <= set(drones_df["hub_base"]), "Toda estación debe tener al menos un dron asignado."

    por_estacion = drones_df["hub_base"].value_counts()
    hubs_df["capacidad"] = [max(2, int(por_estacion.get(h, 0))) for h in hubs_df["hub_id"]]
    return drones_df
