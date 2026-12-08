"""Orquestador: valida, enruta y delega en el especialista correspondiente."""

import time
import uuid

from agent import especialistas, registro
from agent.especialistas import Contador, LimiteHerramientas
from agent.router import enrutar

# Largo máximo del mensaje (igual que la API)
MAX_CARACTERES = 2000
# Mensajes anteriores de la conversación que se pasan al router
MAX_HISTORIAL = 6

MSG_NO_DISPONIBLE = "El asistente no está disponible en este momento, intenta más tarde."
MSG_CAPACIDADES = (
    "Solo puedo ayudarte con reseñas de restaurantes. Puedo:\n"
    "- Responder una reseña: pega el texto y te propongo un borrador de respuesta.\n"
    "- Consultar un restaurante: dime su nombre y te resumo sus estrellas y el sentimiento de sus reseñas."
)


# Devuelve un mensaje de error si la entrada no es válida, o None si está bien
def validar_entrada(mensaje) -> str | None:
    if not isinstance(mensaje, str) or not mensaje.strip():
        return "El mensaje está vacío. Escribe una reseña o el nombre de un restaurante."
    if len(mensaje) > MAX_CARACTERES:
        return f"El mensaje supera el máximo de {MAX_CARACTERES} caracteres ({len(mensaje)})."
    return None


# Deja solo los últimos mensajes válidos del historial, con textos recortados
def limpiar_historial(historial) -> list[dict]:
    limpio = []
    for h in historial or []:
        if not isinstance(h, dict) or not isinstance(h.get("texto"), str):
            continue
        limpio.append({
            "rol": "agente" if h.get("rol") == "agente" else "usuario",
            "texto": h["texto"][:MAX_CARACTERES],
            "ruta": h.get("ruta") if isinstance(h.get("ruta"), str) else None,
        })
    return limpio[-MAX_HISTORIAL:]


# Arma el texto para el usuario a partir del resultado del especialista
def _texto_respuesta(datos: dict) -> str:
    if datos["tipo"] == "error":
        return datos["error"]
    if datos["tipo"] == "borrador":
        c = datos["clasificacion"]
        return (
            f"Clasifiqué la reseña como {c['clase']} ({c['probabilidad']:.0%}). "
            f"Borrador de respuesta (pendiente de tu aprobación):\n\n{datos['borrador']}"
        )
    return datos["resumen"]


# Procesa un mensaje del usuario de punta a punta y devuelve la respuesta con sus eventos
def procesar(mensaje: str, historial: list[dict] | None = None) -> dict:
    id_solicitud = str(uuid.uuid4())
    eventos: list[dict] = []
    historial = limpiar_historial(historial)

    # Arma la salida final del orquestador y la guarda en el registro
    def salida(ruta, respuesta, datos=None):
        resultado = {"id": id_solicitud, "ruta": ruta, "respuesta": respuesta, "datos": datos, "eventos": eventos}
        try:
            registro.guardar_ejecucion(resultado, mensaje, historial)
        except Exception:
            pass  # un fallo al escribir el log no debe romper la respuesta al usuario
        return resultado

    # 1. Validación (sin llamar a Gemini)
    error = validar_entrada(mensaje)
    if error:
        eventos.append({"tipo": "validacion", "error": error})
        return salida(None, error)

    # 2. Router
    inicio = time.perf_counter()
    ruta = enrutar(mensaje, historial)
    eventos.append({
        "tipo": "ruta",
        "ruta": ruta["ruta"],
        "motivo": ruta["motivo"],
        "error_llm": ruta["error_llm"],
        "ms": round((time.perf_counter() - inicio) * 1000, 1),
    })

    # 3. Gemini no disponible
    if ruta["error_llm"]:
        eventos.append({"tipo": "error", "error": ruta["motivo"]})
        return salida(ruta["ruta"], MSG_NO_DISPONIBLE)

    # 4. Delegar según la ruta
    if ruta["ruta"] == "falta_info":
        falta = ruta["falta"] or "más detalles"
        return salida("falta_info", f"Para ayudarte necesito {falta}. ¿Me lo puedes enviar?")
    if ruta["ruta"] == "fuera_de_alcance":
        return salida("fuera_de_alcance", MSG_CAPACIDADES)

    # 5. Especialistas con contador de herramientas compartido
    contador = Contador(maximo=especialistas.MAX_HERRAMIENTAS, eventos=eventos)
    try:
        if ruta["ruta"] == "responder_resena":
            datos = especialistas.especialista_resena(ruta["texto_resena"], contador)
        else:
            datos = especialistas.especialista_restaurante(ruta["restaurante"], contador)
    except LimiteHerramientas as e:
        eventos.append({"tipo": "error", "error": str(e)})
        return salida(ruta["ruta"], f"{e} Intenta con una solicitud más simple.")
    except Exception as e:
        eventos.append({"tipo": "error", "error": f"error inesperado: {e}"})
        return salida(ruta["ruta"], "Ocurrió un error inesperado al procesar tu solicitud.")

    # 6. Errores de herramientas o de Gemini se informan tal cual
    if datos["tipo"] == "error":
        eventos.append({"tipo": "error", "error": datos["error"]})
    return salida(ruta["ruta"], _texto_respuesta(datos), datos)
