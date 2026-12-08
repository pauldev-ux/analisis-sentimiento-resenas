"""Especialistas: usan herramientas (API por HTTP) y Gemini para redactar."""

import json
import time

from agent import tools
from agent.config import ErrorLLM, llm_json

# Máximo de llamadas a herramientas por solicitud
MAX_HERRAMIENTAS = 3

# Cómo debe responder el restaurante según el sentimiento de la reseña
TONO_POR_CLASE = {
    "negativo": "pide disculpas y propone una solución concreta",
    "neutro": "agradece el comentario y se compromete a mejorar",
    "positivo": "agradece el comentario e invita al cliente a volver",
}


class LimiteHerramientas(Exception):
    """Se superó el máximo de llamadas a herramientas en una solicitud."""


class Contador:
    """Cuenta las herramientas usadas en una solicitud y guarda los eventos."""

    # Crea el contador con su límite y la lista de eventos compartida
    def __init__(self, maximo: int = MAX_HERRAMIENTAS, eventos: list | None = None):
        self.maximo = maximo
        self.usadas = 0
        self.eventos = eventos if eventos is not None else []

    # Ejecuta una herramienta si no se superó el límite y registra el evento
    def usar(self, herramienta: str, /, **argumentos) -> dict:
        if self.usadas >= self.maximo:
            self.eventos.append({"tipo": "limite", "herramienta": herramienta, "maximo": self.maximo})
            raise LimiteHerramientas(
                f"Se alcanzó el máximo de {self.maximo} llamadas a herramientas en esta solicitud."
            )
        self.usadas += 1
        inicio = time.perf_counter()
        resultado = tools.HERRAMIENTAS[herramienta]["funcion"](**argumentos)
        self.eventos.append({
            "tipo": "herramienta",
            "herramienta": herramienta,
            "argumentos": argumentos,
            "resultado": resultado,
            "ms": round((time.perf_counter() - inicio) * 1000, 1),
        })
        return resultado

    # Llama a Gemini y registra el evento (también si falla)
    def llm(self, proposito: str, prompt: str, schema: dict) -> dict:
        inicio = time.perf_counter()
        evento = {"tipo": "llm", "proposito": proposito}
        try:
            datos = llm_json(prompt, schema)
            evento["resultado"] = datos
            return datos
        except ErrorLLM as e:
            evento["error"] = str(e)
            raise
        finally:
            evento["ms"] = round((time.perf_counter() - inicio) * 1000, 1)
            self.eventos.append(evento)


# Respuesta del especialista cuando algo falla
def _error(mensaje: str) -> dict:
    return {"tipo": "error", "error": mensaje}


# Clasifica la reseña y pide a Gemini un borrador de respuesta para aprobar
def especialista_resena(texto: str, contador: Contador) -> dict:
    clasificacion = contador.usar("clasificar_resena", texto=texto)
    if not clasificacion["ok"]:
        return _error(clasificacion["error"])

    clase = clasificacion["clase"]
    prompt = f"""Eres el dueño de un restaurante y respondes públicamente una reseña de un cliente.
El modelo de sentimiento clasificó la reseña como: {clase}.
La respuesta debe: {TONO_POR_CLASE.get(clase, TONO_POR_CLASE["neutro"])}.
Reglas: máximo 80 palabras, en español, tono amable y profesional, sin firmar con nombres.
No inventes datos que no estén en la reseña (nombres, platos, fechas, descuentos o promociones).

Reseña: {json.dumps(texto, ensure_ascii=False)}"""
    esquema = {"type": "object", "properties": {"borrador": {"type": "string"}}, "required": ["borrador"]}
    try:
        datos = contador.llm("borrador_respuesta", prompt, esquema)
    except ErrorLLM:
        return _error("No se pudo generar el borrador: el asistente no está disponible en este momento.")

    borrador = str(datos.get("borrador", "")).strip()
    if not borrador:
        return _error("Gemini no devolvió un borrador de respuesta.")
    return {
        "tipo": "borrador",
        "clasificacion": {k: clasificacion[k] for k in ("clase", "probabilidad", "probabilidades")},
        "borrador": borrador,
        "estado": "pendiente_aprobacion",
    }


# Busca el restaurante y pide a Gemini un resumen usando solo esos datos
def especialista_restaurante(nombre: str, contador: Contador) -> dict:
    busqueda = contador.usar("buscar_restaurante", nombre=nombre)
    if not busqueda["ok"]:
        return _error(busqueda["error"])

    restaurantes = busqueda["restaurantes"]
    if not restaurantes:
        return {
            "tipo": "sin_resultados",
            "restaurantes": [],
            "resumen": f"No encontré ningún restaurante que coincida con \"{nombre}\".",
        }

    # Porcentajes legibles para que Gemini no tenga que convertirlos
    datos_prompt = [
        {
            "nombre": r["nombre"],
            "distrito": r["distrito"],
            "estrellas": r["estrellas"],
            "sentimiento_resenas": {c: f"{p:.0%}" for c, p in r["sentimiento"].items()},
        }
        for r in restaurantes
    ]
    prompt = f"""Resume en 2 o 3 frases, en español, la información de estos restaurantes
para su dueño. Usa SOLO estos datos (estrellas, distrito y porcentaje de reseñas negativas,
neutras y positivas según el modelo). No inventes nada más.
El usuario preguntó por: {json.dumps(nombre, ensure_ascii=False)}

Datos: {json.dumps(datos_prompt, ensure_ascii=False)}"""
    esquema = {"type": "object", "properties": {"resumen": {"type": "string"}}, "required": ["resumen"]}
    try:
        datos = contador.llm("resumen_restaurante", prompt, esquema)
    except ErrorLLM:
        return _error("No se pudo generar el resumen: el asistente no está disponible en este momento.")

    resumen = str(datos.get("resumen", "")).strip()
    if not resumen:
        return _error("Gemini no devolvió un resumen.")
    return {"tipo": "resumen", "restaurantes": restaurantes, "resumen": resumen}
