"""Registro de ejecuciones del agente en logs/agente.jsonl (una línea JSON por evento)."""

import json
import threading
from datetime import datetime, timezone

from agent import config

RUTA_LOG = config.RAIZ / "logs" / "agente.jsonl"
RUTA_APROBADAS = config.RAIZ / "logs" / "respuestas_aprobadas.jsonl"

# Evita que dos solicitudes simultáneas mezclen sus líneas
_candado = threading.Lock()


# Fecha y hora actual en formato ISO (UTC)
def _ahora() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# Agrega un registro como una línea JSON al final del archivo
def _agregar_linea(registro: dict, ruta=None) -> None:
    ruta = ruta or RUTA_LOG
    ruta.parent.mkdir(parents=True, exist_ok=True)
    linea = json.dumps(registro, ensure_ascii=False, default=str)
    with _candado, ruta.open("a", encoding="utf-8") as f:
        f.write(linea + "\n")


# Lee todas las líneas válidas del archivo (ignora las corruptas)
def _leer_lineas() -> list[dict]:
    if not RUTA_LOG.exists():
        return []
    registros = []
    with RUTA_LOG.open(encoding="utf-8") as f:
        for linea in f:
            try:
                registros.append(json.loads(linea))
            except json.JSONDecodeError:
                continue
    return registros


# Guarda una ejecución completa del agente (con el historial recibido y el modelo que respondió)
def guardar_ejecucion(resultado: dict, mensaje: str, historial: list[dict] | None = None) -> None:
    eventos = resultado.get("eventos") or []
    # Solo se anota el modelo si en esta solicitud se llamó a Gemini
    uso_gemini = any(e.get("tipo") in ("ruta", "llm") for e in eventos)
    _agregar_linea({
        "tipo": "ejecucion",
        "id": resultado.get("id"),
        "fecha": _ahora(),
        "mensaje": mensaje,
        "historial": historial or [],
        "ruta": resultado.get("ruta"),
        "eventos": eventos,
        "respuesta": resultado.get("respuesta"),
        "datos": resultado.get("datos"),
        "modelo": config.ULTIMO_MODELO if uso_gemini else None,
    })


# Devuelve la ejecución con sus decisiones humanas juntas, o None si no existe
def leer_ejecucion(id_ejecucion: str) -> dict | None:
    ejecucion = None
    decisiones = []
    for r in _leer_lineas():
        if r.get("id") != id_ejecucion:
            continue
        if r.get("tipo") == "ejecucion":
            ejecucion = r
        elif r.get("tipo") == "decision":
            decisiones.append(r)
    if ejecucion is None:
        return None
    ejecucion["eventos"] = list(ejecucion.get("eventos") or []) + decisiones
    ejecucion["decision"] = decisiones[-1] if decisiones else None
    return ejecucion


# Agrega la decisión humana (accion y texto final) como línea nueva; None si el id no existe
def actualizar_ejecucion(id_ejecucion: str, decision: dict) -> dict | None:
    if leer_ejecucion(id_ejecucion) is None:
        return None
    _agregar_linea({
        "tipo": "decision",
        "id": id_ejecucion,
        "fecha": _ahora(),
        "accion": decision.get("accion"),
        "texto_final": decision.get("texto_final"),
    })
    return leer_ejecucion(id_ejecucion)


# Guarda una respuesta aprobada o editada por el dueño en logs/respuestas_aprobadas.jsonl
def guardar_respuesta_aprobada(id_ejecucion: str, resena: str | None, clasificacion: dict | None, texto_final: str) -> None:
    _agregar_linea({
        "id": id_ejecucion,
        "fecha": _ahora(),
        "resena": resena,
        "clasificacion": clasificacion,
        "texto_final": texto_final,
    }, RUTA_APROBADAS)
