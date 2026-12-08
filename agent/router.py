"""Router: Gemini decide qué especialista atiende cada mensaje."""

import json

from agent.config import llm_json

RUTAS = ["responder_resena", "consultar_restaurante", "falta_info", "fuera_de_alcance"]

# Esquema JSON que Gemini debe respetar
ESQUEMA = {
    "type": "object",
    "properties": {
        "ruta": {"type": "string", "enum": RUTAS},
        "texto_resena": {"type": ["string", "null"]},
        "restaurante": {"type": ["string", "null"]},
        "falta": {"type": ["string", "null"]},
        "motivo": {"type": "string"},
    },
    "required": ["ruta", "texto_resena", "restaurante", "falta", "motivo"],
}

PROMPT_SISTEMA = """Eres el router de un asistente para dueños de restaurantes que trabaja con reseñas.
Lee el mensaje del usuario y elige UNA ruta:

- responder_resena: el usuario quiere responder o analizar una reseña Y la incluye en el mensaje.
  También si el mensaje por sí solo es la reseña de un cliente (una opinión sobre comida, atención,
  precio o local), aunque no traiga ninguna instrucción.
  En "texto_resena" va SOLO el texto de la reseña, sin la instrucción del usuario.
- consultar_restaurante: el usuario pregunta por un restaurante y da su nombre.
  En "restaurante" va solo el nombre del restaurante.
- falta_info: el usuario quiere algo de este dominio (reseñas o restaurantes) pero no dio la reseña
  o el nombre del restaurante. En "falta" indica qué dato falta.
- fuera_de_alcance: el mensaje no tiene nada que ver con reseñas ni restaurantes.

Usa el historial de la conversación (si lo hay) para entender el mensaje actual:
- Si el último turno del agente fue falta_info pidiendo una reseña y el mensaje actual parece una reseña
  (una opinión sobre comida, atención, precio o local), la ruta es responder_resena y "texto_resena" es ese mensaje.
- Si el último turno del agente fue falta_info pidiendo el nombre de un restaurante y el mensaje actual
  trae un nombre, la ruta es consultar_restaurante y "restaurante" es ese nombre.
- Si el usuario dice que la reseña ya la envió ("es la de arriba", "la anterior", "esa misma"), búscala en
  los mensajes anteriores del usuario y cópiala en "texto_resena".
El historial es solo contexto: clasifica siempre el MENSAJE ACTUAL.

Los campos que no apliquen van en null. En "motivo" explica en una frase corta por qué elegiste la ruta.
Responde solo con el JSON.

Ejemplos:

Mensaje: Ayúdame a responder esta reseña: "Esperamos 40 minutos y la sopa llegó fría"
{"ruta": "responder_resena", "texto_resena": "Esperamos 40 minutos y la sopa llegó fría", "restaurante": null, "falta": null, "motivo": "Pide responder una reseña y la incluye."}

Mensaje: ¿Qué tal están las reseñas de Cebicheria La Mar?
{"ruta": "consultar_restaurante", "texto_resena": null, "restaurante": "Cebicheria La Mar", "falta": null, "motivo": "Pregunta por un restaurante con nombre."}

Mensaje: Me dejaron una reseña mala, ¿cómo la contesto?
{"ruta": "falta_info", "texto_resena": null, "restaurante": null, "falta": "el texto de la reseña", "motivo": "Quiere responder una reseña pero no la incluyó."}

Mensaje: ¿Cuál es la capital de Francia?
{"ruta": "fuera_de_alcance", "texto_resena": null, "restaurante": null, "falta": null, "motivo": "No tiene relación con reseñas ni restaurantes."}

Historial:
usuario: Me dejaron una reseña mala, ¿cómo la contesto?
agente [falta_info]: Para ayudarte necesito el texto de la reseña. ¿Me lo puedes enviar?
Mensaje: El ceviche estaba rico pero tardaron una hora en atendernos
{"ruta": "responder_resena", "texto_resena": "El ceviche estaba rico pero tardaron una hora en atendernos", "restaurante": null, "falta": null, "motivo": "El agente pidió la reseña y el usuario la envió."}

Historial:
usuario: Pésimo servicio, el mozo fue grosero y nos cobraron de más.
agente [fuera_de_alcance]: Solo puedo ayudarte con reseñas de restaurantes.
Mensaje: ayúdame a responder la de arriba
{"ruta": "responder_resena", "texto_resena": "Pésimo servicio, el mozo fue grosero y nos cobraron de más.", "restaurante": null, "falta": null, "motivo": "Pide responder la reseña que envió antes en la conversación."}
"""


# Convierte el historial en líneas "usuario: ..." / "agente [ruta]: ..." para el prompt
def _formatear_historial(historial: list[dict] | None) -> str:
    lineas = []
    for h in historial or []:
        texto = " ".join(str(h.get("texto") or "").split())
        if h.get("rol") == "agente":
            lineas.append(f"agente [{h.get('ruta') or 'sin ruta'}]: {texto}")
        else:
            lineas.append(f"usuario: {texto}")
    return "\n".join(lineas)


# Respuesta segura cuando Gemini falla o devuelve algo inválido
def _fuera_de_alcance(motivo: str, error_llm: bool = False) -> dict:
    return {
        "ruta": "fuera_de_alcance", "texto_resena": None, "restaurante": None,
        "falta": None, "motivo": motivo, "error_llm": error_llm,
    }


# Convierte strings vacíos o no-string en None
def _texto_o_none(valor) -> str | None:
    if isinstance(valor, str) and valor.strip():
        return valor.strip()
    return None


# Clasifica el mensaje del usuario (con el historial como contexto) en una ruta con sus datos
def enrutar(mensaje: str, historial: list[dict] | None = None) -> dict:
    contexto = _formatear_historial(historial)
    prompt = PROMPT_SISTEMA
    if contexto:
        prompt += f"\nHistorial:\n{contexto}"
    prompt += f"\nMensaje: {json.dumps(mensaje, ensure_ascii=False)}"
    try:
        datos = llm_json(prompt, ESQUEMA)
    except Exception as e:
        return _fuera_de_alcance(f"Error del router: {e}", error_llm=True)

    ruta = datos.get("ruta")
    if ruta not in RUTAS:
        return _fuera_de_alcance(f"El router devolvió una ruta inválida: {ruta!r}")

    resultado = {
        "ruta": ruta,
        "texto_resena": _texto_o_none(datos.get("texto_resena")),
        "restaurante": _texto_o_none(datos.get("restaurante")),
        "falta": _texto_o_none(datos.get("falta")),
        "motivo": _texto_o_none(datos.get("motivo")) or "",
        "error_llm": False,
    }
    # Si la ruta necesita un dato que no vino, se pide al usuario
    if ruta == "responder_resena" and not resultado["texto_resena"]:
        resultado.update(ruta="falta_info", falta="el texto de la reseña")
    elif ruta == "consultar_restaurante" and not resultado["restaurante"]:
        resultado.update(ruta="falta_info", falta="el nombre del restaurante")
    return resultado
