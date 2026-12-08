"""Endpoints del agente: chat, decisión humana (aprobar/editar/rechazar) y registro."""

import threading
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator, model_validator

from agent import agente, config, registro, tools
from src.nlp.preprocess import normalizar

# Agrupa los endpoints bajo /agente
router = APIRouter(prefix="/agente", tags=["agente"])

# Evita que dos decisiones simultáneas sobre el mismo id se registren las dos
_candado_decision = threading.Lock()

ESTADOS = {"aprobar": "aprobado", "editar": "editado", "rechazar": "rechazado"}


# Un mensaje anterior de la conversación (texto recortado a 2000 caracteres)
class MensajeHistorial(BaseModel):
    rol: Literal["usuario", "agente"]
    texto: str
    ruta: str | None = None

    # Recorta textos largos en vez de rechazarlos
    @field_validator("texto")
    @classmethod
    def recortar(cls, v: str) -> str:
        return v[: agente.MAX_CARACTERES]


# JSON de entrada del chat: {"mensaje": "...", "historial": [...]}, con las mismas reglas que /predict
class MensajeEntrada(BaseModel):
    mensaje: str = Field(
        ...,
        max_length=agente.MAX_CARACTERES,
        description=f"Pedido para el asistente (máximo {agente.MAX_CARACTERES} caracteres).",
        examples=['Ayúdame a responder esta reseña: "La comida llegó fría"'],
    )
    historial: list[MensajeHistorial] = Field(
        default_factory=list,
        description=f"Últimos mensajes de la conversación (máximo {agente.MAX_HISTORIAL}).",
    )
    simular_api_caida: bool = Field(
        False,
        description="Solo pruebas (requiere MODO_PRUEBAS=1): las herramientas usan una URL inválida.",
    )

    # Limita la cantidad de mensajes del historial
    @field_validator("historial")
    @classmethod
    def historial_corto(cls, v: list) -> list:
        if len(v) > agente.MAX_HISTORIAL:
            raise ValueError(f"el historial admite como máximo {agente.MAX_HISTORIAL} mensajes")
        return v

    # Rechaza mensajes vacíos o que no tienen ninguna palabra
    @field_validator("mensaje")
    @classmethod
    def no_vacio(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("el texto no puede estar vacío")
        if not normalizar(v):
            raise ValueError("el texto no tiene palabras (solo números, signos o emojis)")
        return v


# JSON de la decisión humana sobre un borrador
class DecisionEntrada(BaseModel):
    id: str = Field(..., description="id de la ejecución que devolvió POST /agente")
    accion: Literal["aprobar", "editar", "rechazar"]
    texto: str | None = Field(None, description="Texto final; obligatorio si accion es 'editar'.")

    # "editar" exige un texto no vacío
    @model_validator(mode="after")
    def texto_si_edita(self):
        if self.accion == "editar" and not (self.texto or "").strip():
            raise ValueError("para 'editar' debes enviar el texto final")
        return self


# Busca en los eventos el texto de la reseña que se clasificó
def _resena_de(ejecucion: dict) -> str | None:
    for e in ejecucion.get("eventos") or []:
        if e.get("tipo") == "herramienta" and e.get("herramienta") == "clasificar_resena":
            return (e.get("argumentos") or {}).get("texto")
    return None


# POST /agente: procesa el pedido con el router y los especialistas
@router.post("")
def conversar(entrada: MensajeEntrada):
    historial = [h.model_dump() for h in entrada.historial]
    if not entrada.simular_api_caida:
        return agente.procesar(entrada.mensaje, historial)
    if not config.MODO_PRUEBAS:
        raise HTTPException(403, "simular_api_caida solo está disponible con MODO_PRUEBAS=1")
    with tools.usar_url(tools.URL_CAIDA):
        return agente.procesar(entrada.mensaje, historial)


# POST /agente/decision: el dueño aprueba, edita o rechaza un borrador pendiente
@router.post("/decision")
def decidir(entrada: DecisionEntrada):
    with _candado_decision:
        ejecucion = registro.leer_ejecucion(entrada.id)
        if ejecucion is None:
            raise HTTPException(404, "ejecución no encontrada")
        datos = ejecucion.get("datos") or {}
        if ejecucion.get("decision") is not None:
            raise HTTPException(409, "esta ejecución ya tiene una decisión registrada")
        if datos.get("estado") != "pendiente_aprobacion":
            raise HTTPException(409, "esta ejecución no tiene un borrador pendiente de aprobación")

        if entrada.accion == "aprobar":
            texto_final = datos.get("borrador")
        elif entrada.accion == "editar":
            texto_final = entrada.texto.strip()
        else:
            texto_final = None

        if texto_final is not None:
            registro.guardar_respuesta_aprobada(
                entrada.id, _resena_de(ejecucion), datos.get("clasificacion"), texto_final
            )
        registro.actualizar_ejecucion(entrada.id, {"accion": entrada.accion, "texto_final": texto_final})

    return {"id": entrada.id, "accion": entrada.accion, "estado": ESTADOS[entrada.accion], "texto_final": texto_final}


# GET /agente/registro/{id}: ejecución completa con eventos y decisión
@router.get("/registro/{id_ejecucion}")
def ver_registro(id_ejecucion: str):
    ejecucion = registro.leer_ejecucion(id_ejecucion)
    if ejecucion is None:
        raise HTTPException(404, "ejecución no encontrada")
    return ejecucion
