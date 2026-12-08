import pytest

from agent import tools

# URLs donde no hay ninguna API escuchando o que no son válidas
URLS_CAIDAS = ["http://127.0.0.1:1", "no-es-una-url"]


# Apunta las herramientas a una URL caída o inválida
@pytest.fixture(params=URLS_CAIDAS)
def api_caida(request, monkeypatch):
    monkeypatch.setattr(tools, "API_URL", request.param)


# clasificar_resena devuelve ok=False con mensaje, sin lanzar excepción
def test_clasificar_api_caida(api_caida):
    r = tools.clasificar_resena("La comida estuvo deliciosa")
    assert r["ok"] is False
    assert isinstance(r["error"], str) and r["error"]


# buscar_restaurante devuelve ok=False con mensaje, sin lanzar excepción
def test_buscar_api_caida(api_caida):
    r = tools.buscar_restaurante("La Mar")
    assert r["ok"] is False
    assert isinstance(r["error"], str) and r["error"]


# El catálogo tiene las dos herramientas con función, descripción y argumentos
def test_catalogo_herramientas():
    assert set(tools.HERRAMIENTAS) == {"clasificar_resena", "buscar_restaurante"}
    for h in tools.HERRAMIENTAS.values():
        assert callable(h["funcion"])
        assert h["descripcion"] and h["argumentos"]


# Una ruta inválida de Gemini se convierte en fuera_de_alcance con el motivo anotado
def test_router_ruta_invalida(monkeypatch):
    from agent import router
    monkeypatch.setattr(router, "llm_json", lambda prompt, schema: {"ruta": "pedir_pizza", "motivo": "x"})
    r = router.enrutar("Quiero una pizza")
    assert r["ruta"] == "fuera_de_alcance"
    assert "inválida" in r["motivo"]
    assert r["error_llm"] is False


# Si Gemini falla, el router no lanza excepción y responde fuera_de_alcance
def test_router_gemini_falla(monkeypatch):
    from agent import router
    from agent.config import ErrorLLM

    def fallar(prompt, schema):
        raise ErrorLLM("sin conexión")

    monkeypatch.setattr(router, "llm_json", fallar)
    r = router.enrutar("Responde esta reseña: muy rico todo")
    assert r["ruta"] == "fuera_de_alcance"
    assert "sin conexión" in r["motivo"]
    assert r["error_llm"] is True


# --- Orquestador (Gemini y herramientas simulados) ---

# Simula el router de Gemini devolviendo siempre la ruta indicada
def _router_fijo(ruta, **campos):
    datos = {"ruta": ruta, "texto_resena": None, "restaurante": None, "falta": None, "motivo": "simulado"}
    datos.update(campos)
    return lambda prompt, schema: datos


# Falla el test si se llama a Gemini desde un especialista
def _gemini_prohibido(prompt, schema):
    raise AssertionError("no se debía llamar a Gemini")


# Entrada vacía o demasiado larga: error claro sin llamar a Gemini
@pytest.mark.parametrize("mensaje", ["", "   ", "a" * 2001])
def test_agente_entrada_invalida(monkeypatch, mensaje):
    from agent import agente, especialistas, router
    monkeypatch.setattr(router, "llm_json", _gemini_prohibido)
    monkeypatch.setattr(especialistas, "llm_json", _gemini_prohibido)
    r = agente.procesar(mensaje)
    assert r["ruta"] is None
    assert "vacío" in r["respuesta"] or "máximo" in r["respuesta"]
    assert r["eventos"][0]["tipo"] == "validacion"


# Herramienta caída: se informa el error y no se llama a Gemini para redactar
def test_agente_herramienta_caida(monkeypatch):
    from agent import agente, especialistas, router
    monkeypatch.setattr(tools, "API_URL", "http://127.0.0.1:1")
    monkeypatch.setattr(router, "llm_json", _router_fijo("responder_resena", texto_resena="Todo frío"))
    monkeypatch.setattr(especialistas, "llm_json", _gemini_prohibido)
    r = agente.procesar("Responde esta reseña: Todo frío")
    assert r["ruta"] == "responder_resena"
    assert "no se pudo conectar" in r["respuesta"]
    assert r["datos"]["tipo"] == "error"
    assert any(e["tipo"] == "herramienta" and e["resultado"]["ok"] is False for e in r["eventos"])


# Límite de herramientas: el Contador corta en la llamada número 4
def test_contador_limite(monkeypatch):
    from agent.especialistas import Contador, LimiteHerramientas
    monkeypatch.setitem(tools.HERRAMIENTAS["buscar_restaurante"], "funcion",
                        lambda nombre: {"ok": True, "restaurantes": []})
    c = Contador(maximo=3)
    for _ in range(3):
        c.usar("buscar_restaurante", nombre="x")
    with pytest.raises(LimiteHerramientas):
        c.usar("buscar_restaurante", nombre="x")
    assert c.eventos[-1]["tipo"] == "limite"


# Límite de herramientas desde el orquestador: respuesta clara sin lanzar excepción
def test_agente_limite_herramientas(monkeypatch):
    from agent import agente, especialistas, router
    monkeypatch.setattr(especialistas, "MAX_HERRAMIENTAS", 0)
    monkeypatch.setattr(router, "llm_json", _router_fijo("consultar_restaurante", restaurante="La Mar"))
    monkeypatch.setattr(especialistas, "llm_json", _gemini_prohibido)
    r = agente.procesar("¿Cómo está La Mar?")
    assert "máximo" in r["respuesta"]
    assert any(e["tipo"] == "limite" for e in r["eventos"])


# Gemini caído en el router: mensaje de no disponible
def test_agente_gemini_caido(monkeypatch):
    from agent import agente, router
    from agent.config import ErrorLLM

    def fallar(prompt, schema):
        raise ErrorLLM("cuota agotada")

    monkeypatch.setattr(router, "llm_json", fallar)
    r = agente.procesar("Responde: muy rico")
    assert r["respuesta"] == agente.MSG_NO_DISPONIBLE


# Camino feliz de reseña: borrador pendiente de aprobación
def test_agente_borrador(monkeypatch):
    from agent import agente, especialistas, router
    monkeypatch.setitem(tools.HERRAMIENTAS["clasificar_resena"], "funcion", lambda texto: {
        "ok": True, "clase": "negativo", "probabilidad": 0.9,
        "probabilidades": {"negativo": 0.9, "neutro": 0.05, "positivo": 0.05}})
    monkeypatch.setattr(router, "llm_json", _router_fijo("responder_resena", texto_resena="Todo frío"))
    monkeypatch.setattr(especialistas, "llm_json", lambda p, s: {"borrador": "Lamentamos lo ocurrido."})
    r = agente.procesar("Responde esta reseña: Todo frío")
    assert r["datos"]["estado"] == "pendiente_aprobacion"
    assert r["datos"]["clasificacion"]["clase"] == "negativo"
    assert "Lamentamos" in r["respuesta"]


# --- Llamada a Gemini con reintentos y modelos de respaldo ---

class _ErrorGemini(Exception):
    """Imita un error de la API de Gemini con su código HTTP."""

    # Guarda el código HTTP del error
    def __init__(self, code):
        super().__init__(f"error {code}")
        self.code = code


# Arma un cliente de Gemini falso cuya generate_content es la función dada
def _cliente_falso(generar):
    from types import SimpleNamespace
    return SimpleNamespace(models=SimpleNamespace(generate_content=generar))


# El primer modelo falla con 503 y el segundo responde: llm_json devuelve su resultado
def test_llm_json_cambia_de_modelo(monkeypatch):
    from types import SimpleNamespace
    from agent import config

    llamadas = []

    # El primer modelo siempre está saturado
    def generar(model, contents, config):
        llamadas.append(model)
        if model == "modelo-a":
            raise _ErrorGemini(503)
        return SimpleNamespace(text='{"ruta": "falta_info"}')

    monkeypatch.setattr(config, "obtener_cliente", lambda: _cliente_falso(generar))
    monkeypatch.setattr(config, "GEMINI_MODELOS", ["modelo-a", "modelo-b"])
    monkeypatch.setattr(config.time, "sleep", lambda s: None)

    assert config.llm_json("hola", {"type": "object"}) == {"ruta": "falta_info"}
    assert config.ULTIMO_MODELO == "modelo-b"
    assert llamadas == ["modelo-a"] * 3 + ["modelo-b"]  # 1 intento + 2 reintentos, luego el siguiente


# Un 404 pasa directo al siguiente modelo sin reintentar; si todos fallan, ErrorLLM
def test_llm_json_404_y_todos_fallan(monkeypatch):
    from agent import config

    llamadas = []

    # Ningún modelo está disponible
    def generar(model, contents, config):
        llamadas.append(model)
        raise _ErrorGemini(404)

    monkeypatch.setattr(config, "obtener_cliente", lambda: _cliente_falso(generar))
    monkeypatch.setattr(config, "GEMINI_MODELOS", ["modelo-a", "modelo-b"])
    with pytest.raises(config.ErrorLLM, match="ningún modelo"):
        config.llm_json("hola", {"type": "object"})
    assert llamadas == ["modelo-a", "modelo-b"]


# --- Registro en JSONL (siempre en una carpeta temporal) ---

# Redirige el log de todos los tests de este archivo a tmp_path para no ensuciar logs/
@pytest.fixture(autouse=True)
def log_temporal(tmp_path, monkeypatch):
    from agent import registro
    ruta = tmp_path / "logs" / "agente.jsonl"
    monkeypatch.setattr(registro, "RUTA_LOG", ruta)
    monkeypatch.setattr(registro, "RUTA_APROBADAS", tmp_path / "logs" / "respuestas_aprobadas.jsonl")
    return ruta


# guardar + leer: crea la carpeta y recupera la ejecución por id
def test_registro_guardar_y_leer(log_temporal, monkeypatch):
    from agent import config, registro
    monkeypatch.setattr(config, "ULTIMO_MODELO", "modelo-x")
    resultado = {"id": "abc", "ruta": "consultar_restaurante", "respuesta": "hola", "datos": None,
                 "eventos": [{"tipo": "ruta", "ruta": "consultar_restaurante"}]}
    registro.guardar_ejecucion(resultado, "¿Cómo está La Mar?")
    assert log_temporal.exists()
    r = registro.leer_ejecucion("abc")
    assert r["mensaje"] == "¿Cómo está La Mar?"
    assert r["modelo"] == "modelo-x"
    assert r["decision"] is None
    assert registro.leer_ejecucion("no-existe") is None


# Sin llamadas a Gemini no se anota modelo (evita arrastrar el de otra solicitud)
def test_registro_sin_gemini_no_anota_modelo(log_temporal, monkeypatch):
    from agent import config, registro
    monkeypatch.setattr(config, "ULTIMO_MODELO", "modelo-viejo")
    registro.guardar_ejecucion({"id": "v", "ruta": None, "respuesta": "vacío",
                                "eventos": [{"tipo": "validacion", "error": "vacío"}]}, "")
    assert registro.leer_ejecucion("v")["modelo"] is None


# actualizar agrega una línea "decision" y leer junta ambas
def test_registro_decision(log_temporal):
    from agent import registro
    registro.guardar_ejecucion({"id": "d1", "ruta": "responder_resena", "respuesta": "borrador", "eventos": []}, "x")
    r = registro.actualizar_ejecucion("d1", {"accion": "editar", "texto_final": "Gracias, lo corregiremos."})
    assert r["decision"]["accion"] == "editar"
    assert r["decision"]["texto_final"] == "Gracias, lo corregiremos."
    assert r["eventos"][-1]["tipo"] == "decision"
    lineas = log_temporal.read_text(encoding="utf-8").splitlines()
    assert len(lineas) == 2  # no se reescribe, se agrega
    assert registro.actualizar_ejecucion("no-existe", {"accion": "aprobar"}) is None


# procesar guarda la ejecución también cuando hay error de validación
def test_procesar_guarda_en_log(log_temporal):
    from agent import agente, registro
    r = agente.procesar("   ")
    guardado = registro.leer_ejecucion(r["id"])
    assert guardado is not None
    assert guardado["eventos"][0]["tipo"] == "validacion"
    assert guardado["respuesta"] == r["respuesta"]


# --- Endpoints /agente (Gemini y herramientas simulados) ---

@pytest.fixture
def cliente_api():
    from fastapi.testclient import TestClient
    from api.main import app
    return TestClient(app)


# Simula Gemini y la herramienta para que POST /agente deje un borrador pendiente
@pytest.fixture
def borrador_simulado(monkeypatch):
    from agent import especialistas, router
    monkeypatch.setattr(router, "llm_json", _router_fijo("responder_resena", texto_resena="La sopa llegó fría"))
    monkeypatch.setattr(especialistas, "llm_json", lambda p, s: {"borrador": "Lamentamos lo de la sopa."})
    monkeypatch.setitem(tools.HERRAMIENTAS["clasificar_resena"], "funcion", lambda texto: {
        "ok": True, "clase": "negativo", "probabilidad": 0.9,
        "probabilidades": {"negativo": 0.9, "neutro": 0.05, "positivo": 0.05}})


# Crea una ejecución con borrador pendiente y devuelve su id
def _crear_pendiente(cliente_api) -> str:
    r = cliente_api.post("/agente", json={"mensaje": "Responde esta reseña: La sopa llegó fría"})
    assert r.status_code == 200
    assert r.json()["datos"]["estado"] == "pendiente_aprobacion"
    return r.json()["id"]


# Mensaje vacío, sin palabras o demasiado largo: 422 con mensaje en español
@pytest.mark.parametrize("mensaje, error", [
    ("   ", "el texto no puede estar vacío"),
    ("123 !!!", "el texto no tiene palabras (solo números, signos o emojis)"),
    ("a" * 2001, "el texto supera el máximo de 2000 caracteres"),
])
def test_endpoint_mensaje_invalido(cliente_api, mensaje, error):
    r = cliente_api.post("/agente", json={"mensaje": mensaje})
    assert r.status_code == 422
    assert r.json()["detalle"][0]["error"] == error


# Aprobar: guarda el borrador como respuesta final y queda en el registro
def test_endpoint_aprobar(cliente_api, borrador_simulado, log_temporal):
    import json
    from agent import registro
    id_ = _crear_pendiente(cliente_api)
    r = cliente_api.post("/agente/decision", json={"id": id_, "accion": "aprobar"})
    assert r.status_code == 200
    assert r.json() == {"id": id_, "accion": "aprobar", "estado": "aprobado",
                        "texto_final": "Lamentamos lo de la sopa."}
    aprobada = json.loads(registro.RUTA_APROBADAS.read_text(encoding="utf-8").splitlines()[0])
    assert aprobada["resena"] == "La sopa llegó fría"
    assert aprobada["clasificacion"]["clase"] == "negativo"
    reg = cliente_api.get(f"/agente/registro/{id_}").json()
    assert reg["decision"]["accion"] == "aprobar"


# Editar guarda el texto del dueño; rechazar no guarda respuesta
def test_endpoint_editar_y_rechazar(cliente_api, borrador_simulado):
    from agent import registro
    id_editar = _crear_pendiente(cliente_api)
    r = cliente_api.post("/agente/decision", json={"id": id_editar, "accion": "editar", "texto": " Mil disculpas. "})
    assert r.json()["estado"] == "editado" and r.json()["texto_final"] == "Mil disculpas."
    id_rechazar = _crear_pendiente(cliente_api)
    r = cliente_api.post("/agente/decision", json={"id": id_rechazar, "accion": "rechazar"})
    assert r.json()["estado"] == "rechazado" and r.json()["texto_final"] is None
    assert len(registro.RUTA_APROBADAS.read_text(encoding="utf-8").splitlines()) == 1


# Editar sin texto: 422
def test_endpoint_editar_sin_texto(cliente_api, borrador_simulado):
    id_ = _crear_pendiente(cliente_api)
    r = cliente_api.post("/agente/decision", json={"id": id_, "accion": "editar", "texto": "  "})
    assert r.status_code == 422
    assert "texto final" in r.json()["detalle"][0]["error"]


# Decidir dos veces: 409
def test_endpoint_decidir_dos_veces(cliente_api, borrador_simulado):
    id_ = _crear_pendiente(cliente_api)
    assert cliente_api.post("/agente/decision", json={"id": id_, "accion": "aprobar"}).status_code == 200
    r = cliente_api.post("/agente/decision", json={"id": id_, "accion": "rechazar"})
    assert r.status_code == 409


# Ejecución sin borrador pendiente (p. ej. fuera de alcance): 409
def test_endpoint_decidir_sin_borrador(cliente_api, monkeypatch):
    from agent import router
    monkeypatch.setattr(router, "llm_json", _router_fijo("fuera_de_alcance"))
    id_ = cliente_api.post("/agente", json={"mensaje": "¿Quién ganó el mundial?"}).json()["id"]
    r = cliente_api.post("/agente/decision", json={"id": id_, "accion": "aprobar"})
    assert r.status_code == 409


# Id inexistente: 404 en decisión y en registro
def test_endpoint_id_inexistente(cliente_api):
    assert cliente_api.post("/agente/decision", json={"id": "no-existe", "accion": "aprobar"}).status_code == 404
    assert cliente_api.get("/agente/registro/no-existe").status_code == 404


# --- Memoria de la conversación (historial) ---

HISTORIAL_FALTA_INFO = [
    {"rol": "usuario", "texto": "Me dejaron una reseña mala, ¿cómo la contesto?", "ruta": None},
    {"rol": "agente", "texto": "Para ayudarte necesito el texto de la reseña.", "ruta": "falta_info"},
]


# El historial llega al prompt del router y queda guardado en el registro
def test_historial_llega_al_router_y_se_registra(monkeypatch, log_temporal):
    from agent import agente, registro, router
    prompts = []

    # Router simulado que guarda el prompt recibido
    def router_espia(prompt, schema):
        prompts.append(prompt)
        return {"ruta": "fuera_de_alcance", "texto_resena": None, "restaurante": None,
                "falta": None, "motivo": "simulado"}

    monkeypatch.setattr(router, "llm_json", router_espia)
    r = agente.procesar("La sopa llegó fría y el mozo fue grosero", HISTORIAL_FALTA_INFO)
    assert "usuario: Me dejaron una reseña mala" in prompts[0]
    assert "agente [falta_info]: Para ayudarte necesito el texto de la reseña." in prompts[0]
    assert prompts[0].rstrip().endswith('Mensaje: "La sopa llegó fría y el mozo fue grosero"')
    assert registro.leer_ejecucion(r["id"])["historial"] == HISTORIAL_FALTA_INFO


# Sin historial el prompt no agrega la sección de historial de la conversación actual
def test_sin_historial(monkeypatch, log_temporal):
    from agent import agente, registro, router
    prompts = []
    monkeypatch.setattr(router, "llm_json", lambda p, s: prompts.append(p) or {"ruta": "fuera_de_alcance", "motivo": "x"})
    r = agente.procesar("hola")
    assert prompts[0] == router.PROMPT_SISTEMA + '\nMensaje: "hola"'
    assert registro.leer_ejecucion(r["id"])["historial"] == []


# El orquestador se queda con los últimos 6 mensajes y recorta textos largos
def test_limpiar_historial():
    from agent.agente import limpiar_historial
    largo = [{"rol": "usuario", "texto": f"m{i}"} for i in range(8)] + [{"rol": "agente", "texto": "x" * 3000}]
    limpio = limpiar_historial(largo)
    assert len(limpio) == 6
    assert limpio[0]["texto"] == "m3"
    assert len(limpio[-1]["texto"]) == 2000


# POST /agente: más de 6 mensajes en el historial es 422; textos largos se recortan
def test_endpoint_historial(cliente_api, monkeypatch, log_temporal):
    from agent import registro, router
    monkeypatch.setattr(router, "llm_json", _router_fijo("fuera_de_alcance"))
    siete = [{"rol": "usuario", "texto": "hola"}] * 7
    r = cliente_api.post("/agente", json={"mensaje": "hola", "historial": siete})
    assert r.status_code == 422
    assert "como máximo 6" in r.json()["detalle"][0]["error"]

    r = cliente_api.post("/agente", json={"mensaje": "hola", "historial": [{"rol": "usuario", "texto": "a" * 2500}]})
    assert r.status_code == 200
    guardado = registro.leer_ejecucion(r.json()["id"])["historial"]
    assert len(guardado[0]["texto"]) == 2000


# --- Modo pruebas: simular la API caída solo para una solicitud ---

# Sin MODO_PRUEBAS=1 el parámetro de prueba se rechaza con 403
def test_simular_api_caida_requiere_modo_pruebas(cliente_api, monkeypatch):
    from agent import config
    monkeypatch.setattr(config, "MODO_PRUEBAS", False)
    r = cliente_api.post("/agente", json={"mensaje": "hola", "simular_api_caida": True})
    assert r.status_code == 403


# Con MODO_PRUEBAS=1 las herramientas usan la URL caída solo en esa solicitud
def test_simular_api_caida(cliente_api, monkeypatch):
    from agent import config, especialistas, router
    monkeypatch.setattr(config, "MODO_PRUEBAS", True)
    monkeypatch.setattr(router, "llm_json", _router_fijo("responder_resena", texto_resena="Todo frío"))
    monkeypatch.setattr(especialistas, "llm_json", _gemini_prohibido)
    r = cliente_api.post("/agente", json={"mensaje": "Responde: Todo frío", "simular_api_caida": True}).json()
    assert r["datos"]["tipo"] == "error"
    assert tools.URL_CAIDA in r["respuesta"]
    assert tools._url_solicitud.get() is None  # no queda activa para otras solicitudes
