"""Herramientas del agente: llaman a la API original por HTTP."""

from contextlib import contextmanager
from contextvars import ContextVar

import httpx

from agent.config import API_URL

# URL alternativa solo para la solicitud actual (modo pruebas: simular API caída)
_url_solicitud: ContextVar[str | None] = ContextVar("url_solicitud", default=None)
URL_CAIDA = "http://127.0.0.1:1"


# Dentro del bloque, las herramientas llaman a la URL indicada (no afecta a otras solicitudes)
@contextmanager
def usar_url(url: str):
    token = _url_solicitud.set(url)
    try:
        yield
    finally:
        _url_solicitud.reset(token)

# Segundos máximos de espera por cada llamada a la API
TIMEOUT = 5.0
# Máximo de restaurantes que devuelve buscar_restaurante
MAX_RESTAURANTES = 3


# Extrae un mensaje legible de una respuesta de error de la API
def _mensaje_error(r: httpx.Response) -> str:
    try:
        cuerpo = r.json()
    except ValueError:
        return f"la API respondió con código {r.status_code}"
    if isinstance(cuerpo, dict) and isinstance(cuerpo.get("detalle"), list):
        return "; ".join(e.get("error", "") for e in cuerpo["detalle"])
    if isinstance(cuerpo, dict) and "detail" in cuerpo:
        return str(cuerpo["detail"])
    return f"la API respondió con código {r.status_code}"


# Hace la petición HTTP y devuelve (datos, None) o (None, mensaje de error); nunca lanza
def _llamar_api(metodo: str, ruta: str, **kwargs) -> tuple[dict | None, str | None]:
    base = _url_solicitud.get() or API_URL
    url = f"{base}{ruta}"
    try:
        r = httpx.request(metodo, url, timeout=TIMEOUT, **kwargs)
    except httpx.TimeoutException:
        return None, f"la API no respondió en {TIMEOUT:g} segundos ({base})"
    except httpx.ConnectError:
        return None, f"no se pudo conectar con la API en {base}; ¿está encendida?"
    except httpx.HTTPError as e:
        return None, f"error de red al llamar a la API ({base}): {e}"
    except Exception as e:
        return None, f"error inesperado al llamar a la API: {e}"
    if r.status_code >= 400:
        return None, _mensaje_error(r)
    try:
        return r.json(), None
    except ValueError:
        return None, "la API devolvió una respuesta que no es JSON"


# Clasifica una reseña con el modelo de la API (POST /predict)
def clasificar_resena(texto: str) -> dict:
    datos, error = _llamar_api("POST", "/predict", json={"texto": texto})
    if error:
        return {"ok": False, "error": error}
    try:
        return {
            "ok": True,
            "clase": datos["clase"],
            "probabilidad": datos["probabilidad"],
            "probabilidades": datos["probabilidades"],
        }
    except (KeyError, TypeError):
        return {"ok": False, "error": "la API devolvió una predicción con formato inesperado"}


# Busca restaurantes por nombre o tipo de comida (GET /restaurantes?buscar=...)
def buscar_restaurante(nombre: str) -> dict:
    datos, error = _llamar_api("GET", "/restaurantes", params={"buscar": nombre})
    if error:
        return {"ok": False, "error": error}
    try:
        restaurantes = [
            {
                "id": r["id"],
                "nombre": r["nombre"],
                "distrito": r["distrito"],
                "estrellas": r["estrellas"],
                "sentimiento": r["sentimiento"],
            }
            for r in datos["restaurantes"][:MAX_RESTAURANTES]
        ]
    except (KeyError, TypeError):
        return {"ok": False, "error": "la API devolvió restaurantes con formato inesperado"}
    return {"ok": True, "restaurantes": restaurantes}


# Catálogo de herramientas: función, descripción y argumentos (para el agente y el LLM)
HERRAMIENTAS = {
    "clasificar_resena": {
        "funcion": clasificar_resena,
        "descripcion": "Clasifica una reseña de restaurante como negativo, neutro o positivo usando el modelo entrenado.",
        "argumentos": {"texto": "string: texto de la reseña (1 a 2000 caracteres)"},
    },
    "buscar_restaurante": {
        "funcion": buscar_restaurante,
        "descripcion": "Busca restaurantes por nombre o tipo de comida; devuelve hasta 3 con distrito, estrellas y porcentaje de sentimiento de sus reseñas.",
        "argumentos": {"nombre": "string: nombre o parte del nombre del restaurante"},
    },
}
