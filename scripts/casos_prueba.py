"""Ejecuta los 5 casos de prueba del agente contra POST /agente y guarda la evidencia en docs/pruebas/.

Uso (con la API levantada con MODO_PRUEBAS=1):  python scripts/casos_prueba.py
"""

import json
import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

RAIZ = Path(__file__).resolve().parent.parent
load_dotenv(RAIZ / ".env")
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").strip().rstrip("/")
CARPETA = RAIZ / "docs" / "pruebas"
# Gemini puede tardar bastante cuando está saturado
TIMEOUT = 300.0

MENSAJE_CASO_1 = "Responde esta reseña: el pollo llegó frío y tardaron una hora"


# Llama a POST /agente y devuelve el JSON (o un dict con "error_http" si falla)
def llamar_agente(mensaje: str, historial=None, simular_api_caida=False) -> dict:
    cuerpo = {"mensaje": mensaje, "historial": historial or []}
    if simular_api_caida:
        cuerpo["simular_api_caida"] = True
    try:
        r = httpx.post(f"{API_URL}/agente", json=cuerpo, timeout=TIMEOUT)
    except httpx.HTTPError as e:
        return {"error_http": f"no se pudo llamar a {API_URL}/agente: {e}"}
    if r.status_code != 200:
        return {"error_http": f"HTTP {r.status_code}: {r.text[:300]}"}
    return r.json()


# Herramientas usadas en la ejecución, con sus argumentos y si funcionaron
def herramientas_de(resultado: dict) -> list[dict]:
    return [
        {"nombre": e["herramienta"], "argumentos": e["argumentos"], "ok": e["resultado"].get("ok")}
        for e in resultado.get("eventos", [])
        if e.get("tipo") == "herramienta"
    ]


# Errores registrados (validación, Gemini, herramientas, límite)
def errores_de(resultado: dict) -> list[str]:
    return [
        e.get("error") or f"límite de {e.get('maximo')} herramientas"
        for e in resultado.get("eventos", [])
        if e.get("tipo") in ("error", "validacion", "limite")
    ]


# Resumen de lo observado en una ejecución
def observado_de(resultado: dict) -> dict:
    if "error_http" in resultado:
        return {"error_http": resultado["error_http"]}
    datos = resultado.get("datos") or {}
    return {
        "ruta": resultado.get("ruta"),
        "respuesta": resultado.get("respuesta"),
        "herramientas": herramientas_de(resultado),
        "clase": (datos.get("clasificacion") or {}).get("clase"),
        "estado": datos.get("estado"),
        "errores": errores_de(resultado),
    }


# Revisa condiciones y devuelve la lista de las que no se cumplieron
def fallas(condiciones: list[tuple[bool, str]]) -> list[str]:
    return [descripcion for cumple, descripcion in condiciones if not cumple]


# Caso 1: reseña válida -> borrador pendiente de aprobación con clase negativo
def caso_1():
    r = llamar_agente(MENSAJE_CASO_1)
    o = observado_de(r)
    problemas = ["error HTTP"] if "error_http" in r else fallas([
        (o["ruta"] == "responder_resena", "ruta distinta de responder_resena"),
        (o["clase"] == "negativo", f"clase {o['clase']!r} en vez de negativo"),
        (o["estado"] == "pendiente_aprobacion", "no hay borrador pendiente de aprobación"),
    ])
    return {
        "escenario": "Entrada válida procesada con el modelo",
        "entrada": MENSAJE_CASO_1,
        "esperado": "ruta responder_resena, clase negativo, borrador pendiente_aprobacion",
        "observado": o, "problemas": problemas, "ids": [r.get("id")],
    }


# Caso 2: consulta de restaurante -> usa buscar_restaurante y devuelve un resumen
def caso_2():
    mensaje = "¿Cómo le va a Cebicheria La Mar?"
    r = llamar_agente(mensaje)
    o = observado_de(r)
    problemas = ["error HTTP"] if "error_http" in r else fallas([
        (o["ruta"] == "consultar_restaurante", "ruta distinta de consultar_restaurante"),
        (any(h["nombre"] == "buscar_restaurante" and h["ok"] for h in o["herramientas"]),
         "no usó buscar_restaurante con éxito"),
        ((r.get("datos") or {}).get("tipo") == "resumen", "no generó un resumen"),
    ])
    return {
        "escenario": "Otra ruta del router (consulta de restaurante)",
        "entrada": mensaje,
        "esperado": "ruta consultar_restaurante, usa buscar_restaurante y resume",
        "observado": o, "problemas": problemas, "ids": [r.get("id")],
    }


# Caso 3: pedido incompleto y, en el turno siguiente, la reseña con el historial
def caso_3():
    turno_1 = "Ayúdame a responder una reseña"
    turno_2 = "La comida está muy mal, la atención es buena pero no sé si volveré"
    r1 = llamar_agente(turno_1)
    o1 = observado_de(r1)
    historial = [
        {"rol": "usuario", "texto": turno_1, "ruta": None},
        {"rol": "agente", "texto": r1.get("respuesta") or "", "ruta": r1.get("ruta")},
    ]
    r2 = llamar_agente(turno_2, historial)
    o2 = observado_de(r2)
    if "error_http" in r1 or "error_http" in r2:
        problemas = ["error HTTP"]
    else:
        problemas = fallas([
            (o1["ruta"] == "falta_info", "el turno 1 no fue falta_info"),
            (o2["ruta"] == "responder_resena", "el turno 2 no fue responder_resena"),
            (any(h["nombre"] == "clasificar_resena" and "comida" in h["argumentos"].get("texto", "")
                 for h in o2["herramientas"]), "el turno 2 no clasificó la reseña enviada"),
        ])
    return {
        "escenario": "Entrada incompleta resuelta en dos turnos (con historial)",
        "entrada": f"1) {turno_1}  2) {turno_2}",
        "esperado": "turno 1 falta_info; turno 2 responder_resena con esa reseña",
        "observado": {"turno_1": o1, "turno_2": o2}, "problemas": problemas,
        "ids": [r1.get("id"), r2.get("id")],
    }


# Caso 4: fuera de alcance -> sin herramientas y sin errores de Gemini
def caso_4():
    mensaje = "¿Cuál es la capital de Francia?"
    r = llamar_agente(mensaje)
    o = observado_de(r)
    problemas = ["error HTTP"] if "error_http" in r else fallas([
        (o["ruta"] == "fuera_de_alcance", "ruta distinta de fuera_de_alcance"),
        (not o["herramientas"], "usó herramientas"),
        (not o["errores"], "hubo errores (¿Gemini no disponible?)"),
    ])
    return {
        "escenario": "Solicitud fuera de alcance",
        "entrada": mensaje,
        "esperado": "ruta fuera_de_alcance, sin herramientas",
        "observado": o, "problemas": problemas, "ids": [r.get("id")],
    }


# Caso 5: servicio de predicción caído -> mensaje claro y sin borrador
def caso_5():
    r = llamar_agente(MENSAJE_CASO_1, simular_api_caida=True)
    o = observado_de(r)
    problemas = ["error HTTP (¿la API corre con MODO_PRUEBAS=1?)"] if "error_http" in r else fallas([
        (o["ruta"] == "responder_resena", "ruta distinta de responder_resena"),
        (any(h["nombre"] == "clasificar_resena" and h["ok"] is False for h in o["herramientas"]),
         "la herramienta no reportó el fallo"),
        (o["estado"] is None and (r.get("datos") or {}).get("tipo") == "error", "se generó un borrador"),
        ("no se pudo conectar" in (o["respuesta"] or ""), "la respuesta no explica que el servicio no responde"),
    ])
    return {
        "escenario": "Fallo del servicio de predicción (API simulada caída)",
        "entrada": f"{MENSAJE_CASO_1}  [simular_api_caida=true]",
        "esperado": "mensaje claro de servicio no disponible, sin borrador",
        "observado": o, "problemas": problemas, "ids": [r.get("id")],
    }


# Texto de una celda de la tabla markdown (sin saltos de línea ni barras)
def celda(texto, largo: int = 140) -> str:
    t = " ".join(str(texto).split()).replace("|", "\\|")
    return t if len(t) <= largo else t[: largo - 1] + "…"


# Resumen corto de lo observado para la tabla
def observado_corto(o: dict) -> str:
    if "turno_1" in o:
        return f"turno 1: {observado_corto(o['turno_1'])} / turno 2: {observado_corto(o['turno_2'])}"
    if "error_http" in o:
        return o["error_http"]
    partes = [f"ruta {o['ruta']}"]
    if o["herramientas"]:
        partes.append("herramientas: " + ", ".join(f"{h['nombre']}({'ok' if h['ok'] else 'falló'})" for h in o["herramientas"]))
    else:
        partes.append("sin herramientas")
    if o["clase"]:
        partes.append(f"clase {o['clase']}")
    if o["estado"]:
        partes.append(o["estado"])
    partes.append(f"«{o['respuesta']}»")
    return "; ".join(partes)


# Ejecuta los casos, guarda los JSON y la matriz, e imprime la tabla
def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        httpx.get(f"{API_URL}/health", timeout=5).raise_for_status()
    except httpx.HTTPError:
        print(f"La API no responde en {API_URL}. Levántala con MODO_PRUEBAS=1 antes de correr este script.")
        return 2

    CARPETA.mkdir(parents=True, exist_ok=True)
    casos = [caso_1, caso_2, caso_3, caso_4, caso_5]
    filas = []
    for n, caso in enumerate(casos, start=1):
        print(f"Caso {n}…", flush=True)
        c = caso()
        evidencia = {
            "caso": n,
            "escenario": c["escenario"],
            "entrada": c["entrada"],
            "esperado": c["esperado"],
            "observado": c["observado"],
            "resultado": "OK" if not c["problemas"] else "FALLO",
            "problemas": c["problemas"],
            "id_registro": c["ids"][0] if len(c["ids"]) == 1 else c["ids"],
        }
        (CARPETA / f"caso_{n}.json").write_text(
            json.dumps(evidencia, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        filas.append(evidencia)

    lineas = [
        "# Matriz de casos de prueba del agente",
        "",
        f"Generada con `python scripts/casos_prueba.py` contra `{API_URL}`. "
        "La evidencia completa de cada caso está en `caso_N.json`; el id permite ver la ejecución "
        "en `logs/agente.jsonl` o en `GET /agente/registro/{id}`.",
        "",
        "| # | Escenario | Entrada | Esperado | Observado | Resultado | ID de registro |",
        "|---|---|---|---|---|---|---|",
    ]
    for f in filas:
        ids = f["id_registro"] if isinstance(f["id_registro"], list) else [f["id_registro"]]
        lineas.append(
            f"| {f['caso']} | {celda(f['escenario'])} | {celda(f['entrada'])} | {celda(f['esperado'])} | "
            f"{celda(observado_corto(f['observado']), 260)} | **{f['resultado']}** | "
            f"{'<br>'.join(f'`{i}`' for i in ids)} |"
        )
    (CARPETA / "matriz.md").write_text("\n".join(lineas) + "\n", encoding="utf-8")

    print()
    print(f"{'#':<3}{'Escenario':<58}{'Resultado':<10}")
    for f in filas:
        print(f"{f['caso']:<3}{f['escenario'][:56]:<58}{f['resultado']:<10}")
        for p in f["problemas"]:
            print(f"     - {p}")
    print(f"\nEvidencia en {CARPETA.relative_to(RAIZ)}")
    return 0 if all(f["resultado"] == "OK" for f in filas) else 1


if __name__ == "__main__":
    sys.exit(main())
