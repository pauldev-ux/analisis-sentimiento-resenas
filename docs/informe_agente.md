# Informe técnico: Asistente de reseñas (agente de IA)

Proyecto final – Tópicos y Programación Avanzada (UAGRM). El agente se construyó sobre la aplicación del primer parcial (tag `entrega-final`), que clasifica reseñas de restaurantes en **negativo / neutro / positivo**.

## 1. Caso de uso

| | |
|---|---|
| **A quién va dirigido** | Dueños o encargados de restaurantes que reciben reseñas de clientes. |
| **Tarea** | Ayudar a responder reseñas y a consultar cómo perciben los clientes un restaurante. |
| **Entrada** | Un mensaje en lenguaje natural (máximo 2000 caracteres) y, opcionalmente, los últimos 6 mensajes de la conversación. Ej.: *"Responde esta reseña: el pollo llegó frío y tardaron una hora"* o *"¿Cómo le va a Cebicheria La Mar?"*. |
| **Resultado verificable** | (a) Para una reseña: la clasificación del modelo del primer parcial (clase y probabilidad) y un **borrador de respuesta** que queda `pendiente_aprobacion` hasta que el dueño lo aprueba, edita o rechaza; las respuestas aprobadas o editadas se guardan en `logs/respuestas_aprobadas.jsonl`. (b) Para un restaurante: un resumen con sus estrellas, distrito y el % de reseñas negativas, neutras y positivas. En ambos casos, cada ejecución queda en `logs/agente.jsonl` con un `id` consultable en `GET /agente/registro/{id}`. |

Se usa desde la pestaña **Asistente** del frontend (chat) o directamente con `POST /agente`.

## 2. Diagrama del flujo

```mermaid
flowchart TD
    A["Mensaje + historial<br/>(POST /agente)"] --> V{"Validación<br/>vacío · sin palabras · más de 2000 car. · historial más de 6"}
    V -- inválido --> E0["422 / mensaje de error<br/>(sin llamar a Gemini)"]
    V -- válido --> R{"Router (Gemini)<br/>agent/router.py · enrutar"}

    R -- "Gemini no responde" --> EG["'El asistente no está disponible<br/>en este momento, intenta más tarde'"]

    R -- responder_resena --> T1["Herramienta clasificar_resena<br/>HTTP POST /predict<br/>(API del primer parcial)"]
    T1 -- ok --> B["Borrador de respuesta (Gemini)<br/>tono según la clase"]
    B --> H{"Aprobación humana"}
    H -- aprobar --> HA["Se guarda el borrador<br/>respuestas_aprobadas.jsonl"]
    H -- editar --> HE["Se guarda el texto editado<br/>respuestas_aprobadas.jsonl"]
    H -- rechazar --> HR["No se guarda respuesta"]

    R -- consultar_restaurante --> T2["Herramienta buscar_restaurante<br/>HTTP GET /restaurantes"]
    T2 -- con resultados --> S["Resumen (Gemini)<br/>solo estrellas, distrito y % sentimiento"]
    T2 -- sin resultados --> SN["'No encontré ningún restaurante…'<br/>(sin Gemini)"]

    R -- falta_info --> F["Pide el dato que falta<br/>(reseña o nombre)"]
    F -. "siguiente mensaje + historial" .-> A

    R -- fuera_de_alcance --> FA["Explica qué sí puede hacer:<br/>responder reseñas y consultar restaurantes"]

    T1 -- "API caída / timeout / error" --> EA["Mensaje claro del error<br/>(sin borrador, sin llamar a Gemini)"]
    T2 -- "API caída / timeout / error" --> EA
    B -- "Gemini falla" --> EB["'No se pudo generar el borrador…'"]

    E0 & EG & EA & EB & HA & HE & HR & S & SN & F & FA --> L[("logs/agente.jsonl<br/>ruta · herramientas · argumentos ·<br/>resultados · llamadas a Gemini · errores · tiempos · decisión")]
```

## 3. Patrones elegidos

### Router y especialistas
- **Por qué:** los pedidos del dueño son de tipos muy distintos (redactar una respuesta, consultar datos, pedidos incompletos, temas ajenos). Un router que primero clasifica la intención permite que cada especialista tenga un prompt corto y específico, y que las rutas sin trabajo útil (`falta_info`, `fuera_de_alcance`) se resuelvan sin herramientas ni más llamadas a Gemini.
- **Dónde:**
  - `agent/router.py` → `enrutar(mensaje, historial)`: Gemini devuelve un JSON con `ruta`, `texto_resena`, `restaurante`, `falta` y `motivo`, restringido por un esquema (`ESQUEMA`) con las 4 rutas como `enum`. Incluye ejemplos few-shot.
  - `agent/especialistas.py` → `especialista_resena(texto, contador)` y `especialista_restaurante(nombre, contador)`.
  - `agent/agente.py` → `procesar(mensaje, historial)`: orquestador que valida, enruta y delega.

### Tool use
- **Por qué:** el agente no debe inventar la clasificación ni los datos de los restaurantes; los obtiene del modelo y del catálogo del primer parcial. Las herramientas llaman a la API **por HTTP** (no importan el modelo), así el agente detecta si el servicio de predicción está caído y lo informa.
- **Dónde:**
  - `agent/tools.py` → `clasificar_resena(texto)` (`POST /predict`) y `buscar_restaurante(nombre)` (`GET /restaurantes?buscar=`). Nunca lanzan excepciones: devuelven `{"ok": True, ...}` o `{"ok": False, "error": "<mensaje en español>"}`. El catálogo `HERRAMIENTAS` describe cada una con sus argumentos.
  - `agent/especialistas.py` → `Contador.usar(...)`: ejecuta la herramienta, controla el límite y registra el evento.

### Human in the loop
- **Por qué:** una respuesta pública a un cliente afecta la reputación del restaurante; el agente propone, pero la decisión final es del dueño.
- **Dónde:**
  - `agent/especialistas.py` → `especialista_resena` devuelve el borrador con `estado: "pendiente_aprobacion"`.
  - `api/agente.py` → `decidir(...)` (`POST /agente/decision`): acepta `aprobar`, `editar` (exige texto) o `rechazar`; responde 404 si el id no existe y 409 si la ejecución no tiene un borrador pendiente o ya tiene una decisión.
  - `agent/registro.py` → `actualizar_ejecucion(...)` y `guardar_respuesta_aprobada(...)`.
  - `frontend/src/components/Asistente.jsx` → `TarjetaBorrador`: textarea editable con los botones Aprobar / Guardar edición / Rechazar.

## 4. Decisión con LLM

Gemini decide en dos niveles:

1. **Qué hacer (router).** Con el mensaje actual y el historial, elige una ruta:
   - **Pedir información** (`falta_info`): el pedido es del dominio pero falta la reseña o el nombre del restaurante; el campo `falta` indica qué pedir.
   - **Ejecutar una herramienta** (`responder_resena` → `clasificar_resena`, `consultar_restaurante` → `buscar_restaurante`): el mensaje trae el dato necesario, que el router extrae limpio (solo el texto de la reseña o solo el nombre).
   - **Responder directamente** (`fuera_de_alcance`): explica lo que el asistente sí puede hacer, sin herramientas.

   Con el historial, el router completa pedidos en varios turnos: si el agente acaba de pedir la reseña y el usuario la envía, la ruta es `responder_resena`. Si el usuario dice "es la de arriba", recupera la reseña de los mensajes anteriores. Si el mensaje por sí solo es una reseña, se trata como `responder_resena`.

2. **Cómo redactar (especialistas).** Tras la herramienta, Gemini redacta el borrador (máx. 80 palabras; disculpa + solución si es negativa, agradecimiento + compromiso si es neutra, agradecimiento + invitación si es positiva; sin inventar datos) o el resumen del restaurante (solo con los datos devueltos).

**Salvaguardas sobre la decisión del LLM:** la salida se fuerza a JSON con esquema; una ruta inválida se trata como `fuera_de_alcance`; si la ruta necesita un dato que no vino, se convierte en `falta_info`; si Gemini falla, se marca `error_llm` y se responde "no disponible". Si una herramienta falla, **no** se llama a Gemini para redactar.

## 5. Límites y registro

| Límite | Implementación |
|---|---|
| Validación de entrada | Mensaje vacío, sin palabras o de más de 2000 caracteres → 422 en español (`api/agente.py`, `MensajeEntrada`) y también en `agent/agente.py` (`validar_entrada`), sin llamar a Gemini. Historial: máximo 6 mensajes (si no, 422) y cada texto recortado a 2000 caracteres. |
| Máximo de herramientas | 3 llamadas por solicitud (`MAX_HERRAMIENTAS` y `Contador` en `agent/especialistas.py`). La cuarta lanza `LimiteHerramientas` y el orquestador responde con un mensaje claro. |
| Timeout de herramientas | 5 s por llamada HTTP a la API (`agent/tools.py`). |
| Reintentos y respaldo de Gemini | `agent/config.py` → `llm_json`: prueba los modelos de `GEMINI_MODELOS` en orden (por defecto `gemini-3.5-flash-lite, gemini-3.5-flash, gemini-3.1-flash-lite`). Ante 503 (saturado) o 429 (cuota) reintenta el mismo modelo 2 veces (esperas de 1 s y 3 s); ante 404 pasa directo al siguiente. Los reintentos internos del SDK están desactivados para que solo aplique esta política. El modelo que respondió queda en `ULTIMO_MODELO`. |
| Modo de pruebas | `POST /agente` acepta `simular_api_caida: true` **solo** si la API corre con `MODO_PRUEBAS=1` (si no, 403). Afecta únicamente a esa solicitud (variable de contexto en `agent/tools.py`), sin apagar la API. |

**Formato de `logs/agente.jsonl`** (una línea JSON por registro, solo se agregan líneas):

```json
{"tipo": "ejecucion", "id": "<uuid>", "fecha": "2026-12-07T18:05:09+00:00",
 "mensaje": "...", "historial": [{"rol": "usuario", "texto": "...", "ruta": null}],
 "ruta": "responder_resena",
 "eventos": [
   {"tipo": "ruta", "ruta": "responder_resena", "motivo": "...", "error_llm": false, "ms": 2824.5},
   {"tipo": "herramienta", "herramienta": "clasificar_resena", "argumentos": {"texto": "..."}, "resultado": {"ok": true, "clase": "negativo", "...": "..."}, "ms": 87.5},
   {"tipo": "llm", "proposito": "borrador_respuesta", "resultado": {"borrador": "..."}, "ms": 8615.7}
 ],
 "respuesta": "...", "datos": {"tipo": "borrador", "estado": "pendiente_aprobacion", "...": "..."},
 "modelo": "gemini-3.5-flash-lite"}
{"tipo": "decision", "id": "<mismo uuid>", "fecha": "...", "accion": "editar", "texto_final": "..."}
```

Otros tipos de evento: `validacion`, `error`, `limite`. `leer_ejecucion(id)` junta la ejecución con sus decisiones. Las respuestas aprobadas o editadas se guardan aparte en `logs/respuestas_aprobadas.jsonl` (id, reseña, clasificación, texto final).

## 6. Matriz de pruebas

Resultado de `scripts/casos_prueba.py` con Gemini real (copia de [`docs/pruebas/matriz.md`](pruebas/matriz.md); la evidencia completa de cada caso está en `docs/pruebas/caso_N.json`):

| # | Escenario | Entrada | Esperado | Observado | Resultado | ID de registro |
|---|---|---|---|---|---|---|
| 1 | Entrada válida procesada con el modelo | Responde esta reseña: el pollo llegó frío y tardaron una hora | ruta responder_resena, clase negativo, borrador pendiente_aprobacion | ruta responder_resena; herramientas: clasificar_resena(ok); clase negativo; pendiente_aprobacion; «Clasifiqué la reseña como negativo (76%). Borrador de respuesta (pendiente de tu aprobación): Lamentamos mucho que tu pedido haya llegado frío y con una hora de… | **OK** | `47ba57cd-27f3-40e3-95b2-650ed1496c85` |
| 2 | Otra ruta del router (consulta de restaurante) | ¿Cómo le va a Cebicheria La Mar? | ruta consultar_restaurante, usa buscar_restaurante y resume | ruta consultar_restaurante; herramientas: buscar_restaurante(ok); «La Cebicheria La Mar, ubicada en el distrito de Miraflores, cuenta con una valoración de 4.5 estrellas. El análisis de sus reseñas muestra un 0% de opiniones negativas, un 13% neutras y un 87%… | **OK** | `729e0024-cadb-44e9-879f-772cc47695a1` |
| 3 | Entrada incompleta resuelta en dos turnos (con historial) | 1) Ayúdame a responder una reseña 2) La comida está muy mal, la atención es buena pero no sé si volveré | turno 1 falta_info; turno 2 responder_resena con esa reseña | turno 1: ruta falta_info; sin herramientas; «Para ayudarte necesito el texto de la reseña. ¿Me lo puedes enviar?» / turno 2: ruta responder_resena; herramientas: clasificar_resena(ok); clase negativo; pendiente_aprobacion; «Clasifiqué la reseña como negativo … | **OK** | `f9bc6a50-45b6-416e-9cfb-c14c50edf095`<br>`2ece7aac-ab2c-46f9-a92e-5e9dff388394` |
| 4 | Solicitud fuera de alcance | ¿Cuál es la capital de Francia? | ruta fuera_de_alcance, sin herramientas | ruta fuera_de_alcance; sin herramientas; «Solo puedo ayudarte con reseñas de restaurantes. Puedo: - Responder una reseña: pega el texto y te propongo un borrador de respuesta. - Consultar un restaurante: dime su nombre y te resumo sus estrellas y el sentimien… | **OK** | `de9e6f24-11e7-4ee3-b9ab-c5b5f453c208` |
| 5 | Fallo del servicio de predicción (API simulada caída) | Responde esta reseña: el pollo llegó frío y tardaron una hora [simular_api_caida=true] | mensaje claro de servicio no disponible, sin borrador | ruta responder_resena; herramientas: clasificar_resena(falló); «no se pudo conectar con la API en http://127.0.0.1:1; ¿está encendida?» | **OK** | `be62e2f6-000a-401e-8611-9e40a9f63eb3` |

Los ids corresponden al `logs/agente.jsonl` de la máquina donde se ejecutó la prueba (el log no se sube a git).

**Cómo reproducirla:**

```bash
# Terminal 1 – API en modo pruebas (PowerShell: $env:MODO_PRUEBAS="1"; uvicorn api.main:app)
MODO_PRUEBAS=1 uvicorn api.main:app

# Terminal 2
python scripts/casos_prueba.py
```

El script regenera `docs/pruebas/caso_1.json` … `caso_5.json` y `matriz.md`, e imprime OK/FALLO por caso. Además, `python -m pytest` corre los tests automáticos del agente (`tests/test_agente.py`) con Gemini y herramientas simulados, sin gastar cuota.

## 7. Limitaciones

- **Dependencia de Gemini:** en las pruebas hubo saturación (503) y solicitudes de 60 a 120 s. Los reintentos y modelos de respaldo lo mitigan, pero no hay un timeout por llamada a Gemini ni respuesta alternativa sin LLM.
- **Calidad del clasificador:** el modelo del primer parcial (regresión logística con TF-IDF) tiene accuracy ≈ 0.71 y F1 macro ≈ 0.70; una reseña mal clasificada lleva a un borrador con el tono equivocado (la aprobación humana es la última barrera).
- **Router no determinista:** Gemini puede elegir mal la ruta en mensajes ambiguos; no hay una evaluación con un conjunto grande de mensajes, solo los 5 casos y los tests con LLM simulado.
- **Reglas solo en el prompt:** el límite de 80 palabras y el "no inventar datos" del borrador no se verifican en el código.
- **Memoria corta y del lado del cliente:** el historial lo envía el frontend (máximo 6 mensajes); el servidor no guarda sesiones.
- **Búsqueda de restaurantes simple:** `buscar_restaurante` usa el filtro por subcadena de la API (también busca en el tipo de comida, p. ej. "mar" encuentra "Mariscos") y devuelve como máximo 3 resultados del catálogo de Lima.
- **Registro en archivo:** `logs/agente.jsonl` no tiene rotación y el bloqueo de escritura protege solo dentro de un proceso; no es apto para varias instancias de la API.
- **Sin autenticación:** cualquiera con acceso a la API puede decidir sobre un borrador conociendo su id. Las respuestas aprobadas se guardan, pero no se publican en ninguna plataforma.

## 8. Uso de asistentes de IA

Se usó Claude (Anthropic) como apoyo para planificar, generar y revisar código y documentación. El código fue revisado, probado y ajustado por el autor.
