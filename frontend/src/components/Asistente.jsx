import { useEffect, useRef, useState } from 'react'
import { decidir, enviarAlAgente, obtenerRegistro } from '../api'
import { COLORES } from './Probabilidades'

// Un ejemplo por cada caso de prueba del router
const EJEMPLOS = [
  {
    nombre: 'Responder reseña negativa',
    texto: 'Ayúdame a responder esta reseña: "Esperamos 45 minutos, la sopa llegó fría y el mozo ni se disculpó"',
  },
  { nombre: 'Consultar La Mar', texto: '¿Cómo están las reseñas de Cebicheria La Mar?' },
  { nombre: 'Pedido incompleto', texto: 'Me dejaron una reseña horrible, ¿qué le contesto?' },
  { nombre: 'Fuera de tema', texto: '¿Quién ganó el mundial 2022?' },
]

const ESTADOS = { aprobado: 'Aprobada', editado: 'Guardada con tu edición', rechazado: 'Rechazada' }

// Mensaje legible cuando fetch falla porque la API no responde
function mensajeDeError(e) {
  if (e instanceof TypeError || e instanceof SyntaxError) return 'No se pudo conectar con la API. ¿Está encendida?'
  return e.message
}

// Últimos 6 mensajes del chat en el formato que espera POST /agente
function armarHistorial(mensajes) {
  return mensajes.slice(-6).map((m) =>
    m.de === 'usuario'
      ? { rol: 'usuario', texto: m.texto, ruta: null }
      : { rol: 'agente', texto: m.error ?? m.resultado.respuesta, ruta: m.resultado?.ruta ?? null },
  )
}

// Indica si la ejecución del agente terminó con un error (validación, herramienta o Gemini)
function tieneError(resultado) {
  return resultado.datos?.tipo === 'error' || resultado.eventos.some((e) => e.tipo === 'error' || e.tipo === 'validacion')
}

export default function Asistente() {
  const [mensajes, setMensajes] = useState([])
  const [texto, setTexto] = useState('')
  const [cargando, setCargando] = useState(false)
  const finRef = useRef(null)

  // Baja hasta el último mensaje cuando llega uno nuevo
  useEffect(() => {
    finRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
  }, [mensajes, cargando])

  // Envía el mensaje al agente y agrega su respuesta al chat
  async function enviar() {
    const mensaje = texto.trim()
    if (!mensaje || cargando) return
    const historial = armarHistorial(mensajes)
    setMensajes((m) => [...m, { de: 'usuario', texto: mensaje }])
    setTexto('')
    setCargando(true)
    try {
      const resultado = await enviarAlAgente(mensaje, historial)
      setMensajes((m) => [...m, { de: 'agente', resultado }])
    } catch (e) {
      setMensajes((m) => [...m, { de: 'agente', error: mensajeDeError(e) }])
    } finally {
      setCargando(false)
    }
  }

  // Reemplaza un resultado del agente (por ejemplo, tras registrar la decisión)
  function actualizarResultado(id, nuevo) {
    setMensajes((m) => m.map((x) => (x.resultado?.id === id ? { ...x, resultado: { ...x.resultado, ...nuevo } } : x)))
  }

  return (
    <section>
      <p className="ayuda">
        Asistente para dueños de restaurantes: pega una reseña para recibir un borrador de respuesta, o pregunta por un
        restaurante.
      </p>
      <div className="ejemplos">
        Probar con:
        {EJEMPLOS.map((e) => (
          <button key={e.nombre} className="chip" onClick={() => setTexto(e.texto)} disabled={cargando}>
            {e.nombre}
          </button>
        ))}
      </div>

      <div className="chat">
        {mensajes.length === 0 && <p className="vacio">Todavía no hay mensajes.</p>}
        {mensajes.map((m, i) =>
          m.de === 'usuario' ? (
            <div key={i} className="burbuja usuario">{m.texto}</div>
          ) : (
            <RespuestaAgente key={i} mensaje={m} onActualizar={actualizarResultado} />
          ),
        )}
        {cargando && <div className="burbuja agente pensando">Pensando…</div>}
        <div ref={finRef} />
      </div>

      <textarea
        value={texto}
        onChange={(e) => setTexto(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault()
            enviar()
          }
        }}
        placeholder="Escribe tu pedido… (Enter para enviar, Shift+Enter para salto de línea)"
        rows={3}
        maxLength={2000}
      />
      <div className="acciones">
        <button className="primario" onClick={enviar} disabled={cargando || !texto.trim()}>
          {cargando ? 'Pensando…' : 'Enviar'}
        </button>
        <span className="contador">{texto.length} / 2000</span>
      </div>
    </section>
  )
}

// Burbuja del agente: texto, tarjeta de borrador (si hay) y registro plegable
function RespuestaAgente({ mensaje, onActualizar }) {
  if (mensaje.error) {
    return (
      <div className="burbuja agente">
        <p className="mensaje-error">⚠ {mensaje.error}</p>
      </div>
    )
  }
  const r = mensaje.resultado
  const esBorrador = r.datos?.tipo === 'borrador'
  return (
    <div className="burbuja agente">
      {esBorrador ? (
        <p>Preparé un borrador de respuesta. Revísalo, edítalo si quieres y decide:</p>
      ) : tieneError(r) ? (
        <p className="mensaje-error">⚠ {r.respuesta}</p>
      ) : (
        <p className="texto-agente">{r.respuesta}</p>
      )}
      {esBorrador && <TarjetaBorrador resultado={r} onActualizar={onActualizar} />}
      <Registro eventos={r.eventos} ruta={r.ruta} />
    </div>
  )
}

// Clasificación + borrador editable + botones Aprobar / Guardar edición / Rechazar
function TarjetaBorrador({ resultado, onActualizar }) {
  const { clasificacion, borrador } = resultado.datos
  const [texto, setTexto] = useState(borrador)
  const [decision, setDecision] = useState(resultado.decision ?? null)
  const [enviando, setEnviando] = useState(false)
  const [error, setError] = useState('')
  const editado = texto.trim() !== borrador.trim()
  const bloqueado = enviando || decision !== null

  // Registra la decisión del dueño y refresca el registro con el nuevo evento
  async function decidirBorrador(accion) {
    setEnviando(true)
    setError('')
    try {
      const d = await decidir(resultado.id, accion, accion === 'editar' ? texto : null)
      setDecision(d)
      try {
        const reg = await obtenerRegistro(resultado.id)
        onActualizar(resultado.id, { eventos: reg.eventos, decision: d })
      } catch {
        onActualizar(resultado.id, { decision: d })
      }
    } catch (e) {
      setError(mensajeDeError(e))
    } finally {
      setEnviando(false)
    }
  }

  return (
    <div className="tarjeta borrador">
      <p className="clase" style={{ color: COLORES[clasificacion.clase] }}>
        {clasificacion.clase.toUpperCase()}
        <span> · {(clasificacion.probabilidad * 100).toFixed(1)} % de confianza</span>
      </p>
      <textarea value={texto} onChange={(e) => setTexto(e.target.value)} rows={4} disabled={bloqueado} />
      {!decision && (
        <div className="acciones">
          <button
            className="primario"
            onClick={() => decidirBorrador('aprobar')}
            disabled={bloqueado || editado}
            title={editado ? 'Modificaste el texto: usa "Guardar edición"' : ''}
          >
            Aprobar
          </button>
          <button className="primario" onClick={() => decidirBorrador('editar')} disabled={bloqueado || !editado || !texto.trim()}>
            Guardar edición
          </button>
          <button className="chip" onClick={() => decidirBorrador('rechazar')} disabled={bloqueado}>
            Rechazar
          </button>
        </div>
      )}
      {decision && (
        <p className={`decision ${decision.estado}`}>
          {ESTADOS[decision.estado]}
          {decision.texto_final && ' · respuesta final guardada'}
        </p>
      )}
      {error && <p className="mensaje-error">⚠ {error}</p>}
    </div>
  )
}

// Resumen corto del resultado de una herramienta
function resumirResultado(herramienta, res) {
  if (!res) return '—'
  if (!res.ok) return `error: ${res.error}`
  if (herramienta === 'clasificar_resena') return `${res.clase} (${(res.probabilidad * 100).toFixed(1)} %)`
  if (herramienta === 'buscar_restaurante') {
    if (!res.restaurantes.length) return 'sin resultados'
    return `${res.restaurantes.length} encontrado(s): ${res.restaurantes.map((x) => x.nombre).join(', ')}`
  }
  return JSON.stringify(res)
}

// Duración legible en ms o s
function duracion(ms) {
  if (ms == null) return ''
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`
}

// Detalle plegable con los pasos que siguió el agente
function Registro({ eventos, ruta }) {
  return (
    <details className="registro">
      <summary>Ver registro{ruta ? ` · ruta: ${ruta}` : ''}</summary>
      <ul>
        {eventos.map((e, i) => (
          <li key={i}>
            <EventoRegistro evento={e} />
          </li>
        ))}
      </ul>
    </details>
  )
}

// Una línea del registro según el tipo de evento
function EventoRegistro({ evento: e }) {
  switch (e.tipo) {
    case 'validacion':
      return <span className="evento-error">Validación: {e.error}</span>
    case 'ruta':
      return (
        <span>
          <b>Router (Gemini)</b> → <code>{e.ruta}</code> · {e.motivo} <i>{duracion(e.ms)}</i>
        </span>
      )
    case 'herramienta':
      return (
        <span>
          <b>Herramienta</b> <code>{e.herramienta}</code>({JSON.stringify(e.argumentos)}) →{' '}
          <span className={e.resultado?.ok ? '' : 'evento-error'}>{resumirResultado(e.herramienta, e.resultado)}</span>{' '}
          <i>{duracion(e.ms)}</i>
        </span>
      )
    case 'llm':
      return (
        <span>
          <b>Gemini</b> <code>{e.proposito}</code> <i>{duracion(e.ms)}</i>
          {e.error && <span className="evento-error"> · error: {e.error}</span>}
        </span>
      )
    case 'limite':
      return <span className="evento-error">Límite de {e.maximo} herramientas alcanzado ({e.herramienta})</span>
    case 'error':
      return <span className="evento-error">Error: {e.error}</span>
    case 'decision':
      return (
        <span>
          <b>Decisión humana</b>: {e.accion}
          {e.texto_final && <> · “{e.texto_final}”</>}
        </span>
      )
    default:
      return <code>{JSON.stringify(e)}</code>
  }
}
