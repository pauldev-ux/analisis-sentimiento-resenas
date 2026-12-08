"""Configuración del agente y cliente de Gemini."""

import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

RAIZ = Path(__file__).resolve().parent.parent
load_dotenv(RAIZ / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
MODELOS_POR_DEFECTO = "gemini-3.5-flash-lite,gemini-3.5-flash,gemini-3.1-flash-lite"
# Modelos en orden de preferencia; si uno falla se prueba el siguiente
GEMINI_MODELOS = [
    m.strip() for m in (os.getenv("GEMINI_MODELOS") or MODELOS_POR_DEFECTO).split(",") if m.strip()
]
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").strip().rstrip("/")
# Habilita opciones solo para pruebas (p. ej. simular la API caída); nunca en producción
MODO_PRUEBAS = os.getenv("MODO_PRUEBAS", "0").strip() == "1"

# Segundos de espera antes de cada reintento (503 saturado o 429 cuota)
ESPERAS_REINTENTO = [1, 3]
CODIGOS_REINTENTO = {429, 503}
CODIGO_NO_DISPONIBLE = 404

# Modelo que respondió en la última llamada exitosa (para el registro)
ULTIMO_MODELO: str | None = None


class ErrorLLM(Exception):
    """Error al configurar o llamar a Gemini."""


_cliente = None


# Crea (una sola vez) el cliente de Gemini sin reintentos internos; falla si no hay API key
def obtener_cliente():
    global _cliente
    if not GEMINI_API_KEY:
        raise ErrorLLM("Falta GEMINI_API_KEY en el archivo .env (copia .env.example a .env).")
    if _cliente is None:
        from google import genai
        from google.genai import types
        _cliente = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)),
        )
    return _cliente


# Llama a un modelo concreto y devuelve el JSON como dict
def _llamar_modelo(cliente, modelo: str, prompt: str, schema: dict) -> dict:
    from google.genai import types

    respuesta = cliente.models.generate_content(
        model=modelo,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=schema,
        ),
    )
    texto = respuesta.text or ""
    try:
        datos = json.loads(texto)
    except json.JSONDecodeError as e:
        raise ErrorLLM(f"{modelo} no devolvió JSON válido") from e
    if not isinstance(datos, dict):
        raise ErrorLLM(f"{modelo} no devolvió un objeto JSON")
    return datos


# Llama a Gemini probando los modelos en orden, con reintentos; devuelve un dict
def llm_json(prompt: str, schema: dict) -> dict:
    global ULTIMO_MODELO
    cliente = obtener_cliente()
    fallos = []
    for modelo in GEMINI_MODELOS:
        for intento in range(len(ESPERAS_REINTENTO) + 1):
            try:
                datos = _llamar_modelo(cliente, modelo, prompt, schema)
                ULTIMO_MODELO = modelo
                return datos
            except ErrorLLM as e:
                fallos.append(str(e))
                break
            except Exception as e:
                codigo = getattr(e, "code", None)
                fallos.append(f"{modelo}: {codigo or type(e).__name__}")
                if codigo in CODIGOS_REINTENTO and intento < len(ESPERAS_REINTENTO):
                    time.sleep(ESPERAS_REINTENTO[intento])
                    continue
                break  # 404, otro error o reintentos agotados: siguiente modelo
    ULTIMO_MODELO = None
    raise ErrorLLM(f"Gemini no respondió con ningún modelo ({'; '.join(fallos)}).")
