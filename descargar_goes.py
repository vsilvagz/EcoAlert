"""
Exporta a Google Drive las detecciones de fuego de GOES-East (ABI L2 FDCF, una imagen
cada 10 minutos) sobre la zona de estudio de EcoAlert o la Región de Valparaíso, una tabla
CSV por temporada CONAF (1 de julio a 30 de junio).

GOES-East fue GOES-16 hasta el 7 de abril de 2025 y GOES-19 desde entonces; el script
une ambas colecciones de Earth Engine.

Requisitos:
    pip install earthengine-api
    Cuenta de Earth Engine con un proyecto de Google Cloud registrado (uso no comercial).

Uso:
    python descargar_goes.py
    python descargar_goes.py --zona region
    python descargar_goes.py --prueba
    python descargar_goes.py --temporadas 2023
    python descargar_goes.py --desde 2024-02-01 --hasta 2024-02-05

Con --desde/--hasta (fechas en hora local) no se usa Drive: las detecciones se consultan
directamente y se guardan en data/goes/, donde las lee la app. Este modo es para períodos
cortos (días); las temporadas completas se exportan con --temporadas a Google Drive y el CSV
resultante se guarda en data/goes/.

Las tareas quedan en https://code.earthengine.google.com/tasks y los CSV en la carpeta
EcoAlert_GOES de Google Drive. La hora viene en UTC (columna t_ms);
ecoalert/goes.py la convierte a hora local al cruzarla con igniciones.csv. Power es la
potencia radiativa del fuego (MW); Temp_K y Area_m2 son la temperatura (K) y el área (m²)
estimadas del fuego dentro del píxel, vacías cuando el algoritmo no las estimó.
"""

import argparse
from pathlib import Path

import ee

# Zonas de descarga (oeste, sur, este, norte):
# - estudio: extensión de data/igniciones.csv (lat -33.35 a -32.71, lon -71.71 a -71.17) con
#   ~10 km de margen, porque el píxel de GOES sobre Valparaíso mide ~2-3 km y tiene error de
#   geolocalización.
# - region: Región de Valparaíso continental, de la costa a la cordillera.
ZONAS = {
    "estudio": [-71.82, -33.45, -71.06, -32.60],
    "region": [-71.90, -34.00, -69.90, -32.00],
}

# Códigos de la máscara que NOAA recomienda para minimizar falsas alarmas:
# 10/11 = fuego procesado/saturado; 30/31 = lo mismo, tras el filtro temporal.
CODIGOS_FUEGO = [10, 11, 30, 31]

CAMBIO_SATELITE = "2025-04-07T18:30:00"
COLUMNAS = ["hora_utc", "t_ms", "lat", "lon", "Mask", "Power", "Temp_K", "Area_m2", "satelite"]

# Temp y Area vienen codificadas en la colección: valor físico = codificado × escala + offset.
# Los valores codificados negativos indican que el algoritmo no estimó la variable.
ESCALA_TEMP, OFFSET_TEMP = 0.0549367, 400.0      # kelvin
ESCALA_AREA, OFFSET_AREA = 60.98, 4000.0         # m² de fuego dentro del píxel


def _decodificar(valor, escala, offset):
    v = ee.Number(valor)
    return ee.Algorithms.If(v.gte(0), v.multiply(escala).add(offset), None)


def coleccion(ini, fin):
    """GOES-East FDCF entre ini y fin, con la propiedad 'satelite'."""
    g16 = (ee.ImageCollection("NOAA/GOES/16/FDCF")
           .filterDate(ini, fin).filterDate("2017-01-01", CAMBIO_SATELITE)
           .map(lambda img: img.set("satelite", "GOES-16")))
    g19 = (ee.ImageCollection("NOAA/GOES/19/FDCF")
           .filterDate(ini, fin).filterDate(CAMBIO_SATELITE, "2100-01-01")
           .map(lambda img: img.set("satelite", "GOES-19")))
    return g16.merge(g19)


def detecciones(zona):
    def _detecciones(img):
        mascara = img.select("Mask")
        fuego = mascara.remap(CODIGOS_FUEGO, [1] * len(CODIGOS_FUEGO), 0)
        pixeles = img.select(["Mask", "Power", "Temp", "Area"]).updateMask(fuego)
        puntos = pixeles.sample(region=zona, projection=mascara.projection(), geometries=True)
        t = img.date()

        def _anotar(f):
            xy = f.geometry().transform("EPSG:4326", 1).coordinates()
            return f.set({
                "Temp_K": _decodificar(f.get("Temp"), ESCALA_TEMP, OFFSET_TEMP),
                "Area_m2": _decodificar(f.get("Area"), ESCALA_AREA, OFFSET_AREA),
                "hora_utc": t.format("YYYY-MM-dd HH:mm", "UTC"),
                "t_ms": t.millis(),
                "satelite": img.get("satelite"),
                "lon": xy.get(0),
                "lat": xy.get(1),
            })

        return puntos.map(_anotar)

    return _detecciones


def prueba(zona):
    """
    Consulta rápida (sin exportar) del incendio de Viña del Mar del 2-feb-2024, entre las
    12:00 y las 18:00 hora local. En igniciones.csv (FIRMS) su primera detección es a las
    14:47 (evento F20240202-0451). Muestra, cada 10 minutos, los píxeles con fuego que GOES
    detectó en la zona, para compararlos con esa referencia.
    """
    import pandas as pd

    tabla = coleccion("2024-02-02T15:00", "2024-02-02T21:00").filterBounds(zona).map(detecciones(zona)).flatten()
    filas = [f["properties"] for f in tabla.limit(5000).getInfo()["features"]]
    print(f"Detecciones GOES en la zona: {len(filas)}")
    if not filas:
        print("No hay detecciones en la zona y el período consultados.")
        return
    por_hora = {}
    for p in filas:
        local = pd.Timestamp(p["t_ms"], unit="ms", tz="UTC").tz_convert("America/Santiago")
        por_hora.setdefault(local.strftime("%H:%M"), []).append(p)
    print("Hora local | píxeles | FRP máx (MW) | primer píxel (lat, lon)")
    for hora in sorted(por_hora):
        ps = por_hora[hora]
        frp = max((p.get("Power") or 0) for p in ps)
        print(f"  {hora}    | {len(ps):7d} | {frp:12.1f} | ({ps[0]['lat']:.3f}, {ps[0]['lon']:.3f})")
    print("Referencia FIRMS: 14:47 en (-33.176, -71.510)")


LIMITE_GETINFO = 5000  # máximo de elementos que Earth Engine devuelve en una consulta directa


def exportar_local(zona, desde, hasta, salida, horas_bloque=6):
    """Consulta las detecciones entre dos fechas locales, por bloques, y las guarda en un CSV."""
    import pandas as pd

    t = pd.Timestamp(desde).tz_localize("America/Santiago").tz_convert("UTC")
    fin = pd.Timestamp(hasta).tz_localize("America/Santiago").tz_convert("UTC")
    filas = []
    while t < fin:
        t2 = min(t + pd.Timedelta(hours=horas_bloque), fin)
        tabla = (coleccion(t.strftime("%Y-%m-%dT%H:%M:%S"), t2.strftime("%Y-%m-%dT%H:%M:%S"))
                 .filterBounds(zona).map(detecciones(zona)).flatten())
        feats = tabla.limit(LIMITE_GETINFO + 1).getInfo()["features"]
        if len(feats) > LIMITE_GETINFO:
            if horas_bloque <= 1:
                raise RuntimeError(f"Más de {LIMITE_GETINFO} detecciones en una hora desde {t}; para períodos con tantas detecciones se usa --temporadas.")
            filas.extend(exportar_bloques(zona, t, t2, max(horas_bloque // 3, 1)))
        else:
            filas.extend(f["properties"] for f in feats)
        local = t.tz_convert("America/Santiago")
        print(f"  {local:%Y-%m-%d %H:%M} → {len(filas)} detecciones acumuladas")
        t = t2
    df = pd.DataFrame(filas, columns=COLUMNAS).sort_values("t_ms")
    salida = Path(salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(salida, index=False)
    print(f"Guardado {salida} ({len(df)} detecciones)")


def exportar_bloques(zona, t, fin, horas_bloque):
    """Repite la consulta en bloques más cortos cuando un bloque supera el límite."""
    filas = []
    while t < fin:
        t2 = min(t + pd_timedelta_h(horas_bloque), fin)
        tabla = (coleccion(t.strftime("%Y-%m-%dT%H:%M:%S"), t2.strftime("%Y-%m-%dT%H:%M:%S"))
                 .filterBounds(zona).map(detecciones(zona)).flatten())
        feats = tabla.limit(LIMITE_GETINFO + 1).getInfo()["features"]
        if len(feats) > LIMITE_GETINFO:
            if horas_bloque <= 1:
                raise RuntimeError(f"Más de {LIMITE_GETINFO} detecciones en una hora desde {t}; para períodos con tantas detecciones se usa --temporadas.")
            filas.extend(exportar_bloques(zona, t, t2, max(horas_bloque // 3, 1)))
        else:
            filas.extend(f["properties"] for f in feats)
        t = t2
    return filas


def pd_timedelta_h(horas):
    import pandas as pd
    return pd.Timedelta(hours=horas)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--proyecto", default="project-1a1dd894-a13a-4e7e-832", help="ID del proyecto de Google Cloud")
    parser.add_argument("--prueba", action="store_true",
                        help="Solo consulta el incendio del 2-feb-2024 y muestra el resultado, sin exportar")
    parser.add_argument("--temporadas", nargs="+", type=int, default=[2020, 2021, 2022, 2023, 2024, 2025],
                        help="Año de inicio de cada temporada CONAF (1-jul a 30-jun)")
    parser.add_argument("--carpeta", default="EcoAlert_GOES", help="Carpeta de destino en Google Drive")
    parser.add_argument("--zona", choices=sorted(ZONAS), default="estudio",
                        help="estudio: área de igniciones.csv; region: Región de Valparaíso continental")
    parser.add_argument("--desde", help="Fecha local de inicio (AAAA-MM-DD) para exportar sin Drive")
    parser.add_argument("--hasta", help="Fecha local de término (AAAA-MM-DD, exclusiva) para exportar sin Drive")
    parser.add_argument("--salida", help="CSV de salida para --desde/--hasta (por defecto, data/goes/)")
    args = parser.parse_args()

    ee.Authenticate()
    ee.Initialize(project=args.proyecto)
    zona = ee.Geometry.Rectangle(ZONAS[args.zona])

    if args.prueba:
        prueba(ee.Geometry.Rectangle(ZONAS["estudio"]))
        return

    if args.desde or args.hasta:
        if not (args.desde and args.hasta):
            parser.error("--desde y --hasta van juntos")
        salida = args.salida or Path(__file__).resolve().parent / "data" / "goes" / f"goes_{args.zona}_{args.desde}_{args.hasta}.csv"
        exportar_local(zona, args.desde, args.hasta, salida)
        return

    for anio in args.temporadas:
        ini, fin = f"{anio}-07-01", f"{anio + 1}-07-01"
        tabla = coleccion(ini, fin).filterBounds(zona).map(detecciones(zona)).flatten()
        tarea = ee.batch.Export.table.toDrive(
            collection=tabla,
            description=f"goes_{args.zona}_{anio}_{anio + 1}",
            folder=args.carpeta,
            fileFormat="CSV",
            selectors=COLUMNAS,
        )
        tarea.start()
        print(f"Temporada {anio}-{anio + 1}: tarea {tarea.id} enviada")


if __name__ == "__main__":
    main()
