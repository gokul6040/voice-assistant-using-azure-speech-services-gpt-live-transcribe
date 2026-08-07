import { useCallback, useEffect, useRef, useState } from 'react'

type VoiceState =
  | 'idle'
  | 'starting'
  | 'listening'
  | 'thinking'
  | 'searching'
  | 'speaking'
  | 'stopping'
  | 'error'

interface VoiceSnapshot {
  state: VoiceState
  detail: string
  provider: string
  inputLevel: number
  sessionActive: boolean
  ready: boolean
}

interface StateConfig {
  title: string
  color: string
  rgb: string
}

const INITIAL_SNAPSHOT: VoiceSnapshot = {
  state: 'idle',
  detail: 'Select Start to begin a voice session',
  provider: 'Voice services not started',
  inputLevel: 0,
  sessionActive: false,
  ready: false,
}

const STATE_CONFIG: Record<VoiceState, StateConfig> = {
  idle: { title: 'Ready', color: '#56DCE6', rgb: '86, 220, 230' },
  starting: { title: 'Starting', color: '#A78BFA', rgb: '167, 139, 250' },
  listening: { title: 'Listening', color: '#4EF2A6', rgb: '78, 242, 166' },
  thinking: { title: 'Processing', color: '#6EA8FF', rgb: '110, 168, 255' },
  searching: { title: 'Searching', color: '#C084FC', rgb: '192, 132, 252' },
  speaking: { title: 'Speaking', color: '#FFB45C', rgb: '255, 180, 92' },
  stopping: { title: 'Ending session', color: '#FF7A8A', rgb: '255, 122, 138' },
  error: { title: 'Service unavailable', color: '#FF6078', rgb: '255, 96, 120' },
}

function useVoiceBridge() {
  const [snapshot, setSnapshot] = useState<VoiceSnapshot>(INITIAL_SNAPSHOT)
  const [connected, setConnected] = useState(false)
  const [commandPending, setCommandPending] = useState(false)

  useEffect(() => {
    let active = true
    const source = new EventSource('/api/events')
    const notifyClosing = () => {
      navigator.sendBeacon('/api/client/closed')
    }

    source.onopen = () => {
      if (active) setConnected(true)
    }
    source.onmessage = (event) => {
      if (!active) return
      try {
        setSnapshot(JSON.parse(event.data) as VoiceSnapshot)
      } catch {
        setConnected(false)
      }
    }
    source.onerror = () => {
      if (active) setConnected(false)
    }
    window.addEventListener('pagehide', notifyClosing)

    return () => {
      active = false
      window.removeEventListener('pagehide', notifyClosing)
      source.close()
    }
  }, [])

  const sendCommand = useCallback(async (command: 'start' | 'stop') => {
    setCommandPending(true)
    try {
      const response = await fetch(`/api/session/${command}`, { method: 'POST' })
      if (!response.ok) throw new Error('Voice command failed')
      const next = (await response.json()) as VoiceSnapshot
      setSnapshot(next)
    } catch {
      setSnapshot((current) => ({
        ...current,
        state: 'error',
        detail: 'The local voice service is not responding',
        inputLevel: 0,
      }))
    } finally {
      setCommandPending(false)
    }
  }, [])

  return { snapshot, connected, commandPending, sendCommand }
}

function OrbWaveform({
  state,
  inputLevel,
  size,
}: {
  state: VoiceState
  inputLevel: number
  size: number
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const stateRef = useRef(state)
  const levelRef = useRef(inputLevel)
  stateRef.current = state
  levelRef.current = inputLevel

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const context = canvas.getContext('2d')
    if (!context) return

    const center = size / 2
    const radius = size * 0.37
    let frame = 0
    let smoothedLevel = 0

    const draw = (time: number) => {
      const currentState = stateRef.current
      const config = STATE_CONFIG[currentState]
      const phase = time * 0.001
      const targetLevel = currentState === 'listening' ? levelRef.current : 0
      const smoothing = targetLevel > smoothedLevel ? 0.36 : 0.16
      smoothedLevel += (targetLevel - smoothedLevel) * smoothing
      if (smoothedLevel < 0.008) smoothedLevel = 0

      context.clearRect(0, 0, size, size)
      context.save()
      context.beginPath()
      context.arc(center, center, radius, 0, Math.PI * 2)
      context.clip()

      const barCount = 29
      const barWidth = 4
      const gap = 3
      const totalWidth = barCount * (barWidth + gap) - gap
      const startX = center - totalWidth / 2

      for (let index = 0; index < barCount; index += 1) {
        let amplitude = 0
        if (currentState === 'listening') {
          const texture =
            0.55 +
            Math.abs(Math.sin(phase * 5.2 + index * 0.51)) * 0.35 +
            Math.abs(Math.sin(phase * 2.7 - index * 0.23)) * 0.22
          amplitude = smoothedLevel * texture
        } else if (currentState === 'thinking' || currentState === 'starting') {
          amplitude = Math.abs(Math.sin(phase * 1.65 + index * 0.34)) * 0.48
        } else if (currentState === 'searching') {
          amplitude =
            Math.abs(Math.sin(phase * 3.4 + index * 0.29)) *
            (0.3 + 0.34 * Math.sin(phase * 0.9) ** 2)
        } else if (currentState === 'speaking') {
          amplitude =
            Math.abs(
              Math.sin(phase * 3.5 + index * 0.46) * 0.55 +
                Math.sin(phase * 5.1 + index * 0.21) * 0.27,
            ) * 0.92
        } else if (currentState === 'stopping') {
          amplitude = Math.abs(Math.sin(phase * 1.3 + index * 0.22)) * 0.2
        }

        const envelope = 0.58 + 0.42 * Math.sin((Math.PI * (index + 1)) / (barCount + 1))
        const height = Math.max(3, amplitude * radius * 1.7 * envelope)
        const x = startX + index * (barWidth + gap)
        const y = center - height / 2
        context.fillStyle = `rgba(${config.rgb}, ${0.58 + Math.min(1, amplitude) * 0.42})`
        context.beginPath()
        context.roundRect(x, y, barWidth, height, 2)
        context.fill()
      }

      context.restore()
      frame = requestAnimationFrame(draw)
    }

    frame = requestAnimationFrame(draw)
    return () => cancelAnimationFrame(frame)
  }, [size])

  return <canvas ref={canvasRef} width={size} height={size} className="orb-waveform" />
}

function SideWaveform({ state, inputLevel }: { state: VoiceState; inputLevel: number }) {
  const leftRef = useRef<HTMLCanvasElement>(null)
  const rightRef = useRef<HTMLCanvasElement>(null)
  const stateRef = useRef(state)
  const levelRef = useRef(inputLevel)
  stateRef.current = state
  levelRef.current = inputLevel

  useEffect(() => {
    const leftCanvas = leftRef.current
    const rightCanvas = rightRef.current
    if (!leftCanvas || !rightCanvas) return
    const left = leftCanvas.getContext('2d')
    const right = rightCanvas.getContext('2d')
    if (!left || !right) return

    const width = leftCanvas.width
    const height = leftCanvas.height
    const centerY = height / 2
    let frame = 0
    let smoothedLevel = 0

    const amplitudeFor = (index: number, time: number) => {
      const currentState = stateRef.current
      const phase = time * 0.001
      const falloff = Math.pow(1 - index / 52, 1.35)
      const targetLevel = currentState === 'listening' ? levelRef.current : 0
      const smoothing = targetLevel > smoothedLevel ? 0.34 : 0.14
      smoothedLevel += (targetLevel - smoothedLevel) * smoothing
      if (smoothedLevel < 0.008) smoothedLevel = 0

      if (currentState === 'listening') {
        const texture = 0.55 + Math.abs(Math.sin(phase * 5 + index * 0.43)) * 0.62
        return smoothedLevel * texture * falloff
      }
      if (currentState === 'thinking' || currentState === 'starting') {
        return Math.abs(Math.sin(phase * 1.65 + index * 0.31)) * 0.42 * falloff
      }
      if (currentState === 'searching') {
        return Math.abs(Math.sin(phase * 3.3 + index * 0.38)) * 0.55 * falloff
      }
      if (currentState === 'speaking') {
        return (
          Math.abs(
            Math.sin(phase * 3.2 + index * 0.45) * 0.52 +
              Math.sin(phase * 4.8 + index * 0.2) * 0.26,
          ) *
          0.9 *
          falloff
        )
      }
      if (currentState === 'stopping') {
        return Math.abs(Math.sin(phase * 1.2 + index * 0.2)) * 0.16 * falloff
      }
      return 0
    }

    const draw = (time: number) => {
      left.clearRect(0, 0, width, height)
      right.clearRect(0, 0, width, height)
      const config = STATE_CONFIG[stateRef.current]

      for (let index = 0; index < 52; index += 1) {
        const amplitude = amplitudeFor(index, time)
        const barHeight = Math.max(1.5, amplitude * height * 0.72)
        const alpha = amplitude === 0 ? 0.09 : 0.16 + Math.min(1, amplitude) * 0.72
        const leftX = width - (index + 1) * 6
        const rightX = index * 6
        const y = centerY - barHeight / 2
        left.fillStyle = `rgba(${config.rgb}, ${alpha})`
        right.fillStyle = `rgba(${config.rgb}, ${alpha})`
        if (leftX >= 0) left.fillRect(leftX, y, 2, barHeight)
        if (rightX <= width) right.fillRect(rightX, y, 2, barHeight)
      }

      frame = requestAnimationFrame(draw)
    }

    frame = requestAnimationFrame(draw)
    return () => cancelAnimationFrame(frame)
  }, [])

  return (
    <>
      <canvas ref={leftRef} width={320} height={150} className="side-wave side-wave-left" />
      <canvas ref={rightRef} width={320} height={150} className="side-wave side-wave-right" />
    </>
  )
}

function Orb({ state, inputLevel }: { state: VoiceState; inputLevel: number }) {
  const config = STATE_CONFIG[state]
  const active =
    state === 'listening'
      ? inputLevel > 0.015
      : state !== 'idle' && state !== 'error'

  return (
    <div
      className={`orb ${active ? 'orb-active' : ''}`}
      style={{ '--state-color': config.color, '--state-rgb': config.rgb } as React.CSSProperties}
    >
      {active && (
        <>
          <div className="pulse-ring pulse-ring-one" />
          <div className="pulse-ring pulse-ring-two" />
          <div className="pulse-ring pulse-ring-three" />
        </>
      )}
      <div className="orb-frame" />
      <div className="orb-body">
        <OrbWaveform state={state} inputLevel={inputLevel} size={244} />
        <div className="orb-highlight" />
      </div>
    </div>
  )
}

function StateProgress({ state }: { state: VoiceState }) {
  const stages = ['listening', 'thinking', 'speaking'] as const
  const normalizedState = state === 'searching' ? 'thinking' : state
  const activeIndex = stages.indexOf(normalizedState as (typeof stages)[number])

  return (
    <div className="state-progress" aria-hidden="true">
      {stages.map((stage, index) => (
        <div className="progress-segment" key={stage}>
          <span
            className={`progress-dot ${index === activeIndex ? 'progress-dot-active' : ''}`}
            style={{ '--dot-color': STATE_CONFIG[stage].color } as React.CSSProperties}
          />
          {index < stages.length - 1 && <span className="progress-line" />}
        </div>
      ))}
    </div>
  )
}

function App() {
  const { snapshot, connected, commandPending, sendCommand } = useVoiceBridge()
  const config = STATE_CONFIG[snapshot.state]
  const startDisabled =
    commandPending || !snapshot.ready || snapshot.sessionActive || snapshot.state === 'starting'
  const stopDisabled =
    commandPending || !snapshot.sessionActive || snapshot.state === 'stopping'

  return (
    <main
      className="app-shell"
      style={{ '--state-color': config.color, '--state-rgb': config.rgb } as React.CSSProperties}
    >
      <div className="ambient-glow" />
      <div className="corner-pattern corner-pattern-tl" />
      <div className="corner-pattern corner-pattern-tr" />
      <div className="corner-pattern corner-pattern-bl" />
      <div className="corner-pattern corner-pattern-br" />

      <header className="app-header">
        <div className={`connection-dot ${connected ? 'connection-dot-online' : ''}`} />
        <span>VOICE ASSISTANT</span>
      </header>

      <section className="voice-stage" aria-live="polite">
        <div className="wave-zone">
          <SideWaveform state={snapshot.state} inputLevel={snapshot.inputLevel} />
          <Orb state={snapshot.state} inputLevel={snapshot.inputLevel} />
        </div>

        <div className="status-block">
          <h1>{config.title}</h1>
          <p>{snapshot.detail}</p>
        </div>

        <StateProgress state={snapshot.state} />

        <div className="controls">
          <button
            className="control control-start"
            type="button"
            disabled={startDisabled}
            onClick={() => void sendCommand('start')}
            aria-label="Start listening"
          >
            <span className="microphone-glyph" aria-hidden="true">
              <span className="microphone-capsule" />
              <span className="microphone-arc" />
              <span className="microphone-stem" />
            </span>
            <span className="control-label">Start</span>
          </button>

          <button
            className="control control-stop"
            type="button"
            disabled={stopDisabled}
            onClick={() => void sendCommand('stop')}
            aria-label="End voice session"
          >
            <span className="stop-glyph" aria-hidden="true" />
            <span className="control-label">End session</span>
          </button>
        </div>
      </section>

      <footer className="app-footer">
        <div className="service-name">{snapshot.provider}</div>
        <div className="language-list">ARABIC&nbsp;&nbsp; ENGLISH&nbsp;&nbsp; MALAYALAM</div>
        <div className="privacy-note">PRIVATE SESSION&nbsp;&nbsp; CLOSE THIS WINDOW TO EXIT</div>
      </footer>
    </main>
  )
}

export default App
