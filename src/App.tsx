import { useCallback, useEffect, useRef, useState } from 'react'
import { BarChart3, Mic, PieChart, Square, Users } from 'lucide-react'

type AgentMode = 'saudi' | 'company'

const AGENT_MODE_STORAGE_KEY = 'turnb.voice-agent-mode'

function storedAgentMode(): AgentMode {
  try {
    return window.localStorage.getItem(AGENT_MODE_STORAGE_KEY) === 'company'
      ? 'company'
      : 'saudi'
  } catch {
    return 'saudi'
  }
}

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
  subtitleText: string
  subtitleSpeaker: 'user' | 'assistant' | null
  subtitleLocale: string | null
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
  subtitleText: '',
  subtitleSpeaker: null,
  subtitleLocale: null,
}

const STATE_CONFIG: Record<VoiceState, StateConfig> = {
  idle: { title: 'Ready', color: '#63f4d0', rgb: '99, 244, 208' },
  starting: { title: 'Starting', color: '#f2cf83', rgb: '242, 207, 131' },
  listening: { title: 'Listening', color: '#58f7d1', rgb: '88, 247, 209' },
  thinking: { title: 'Thinking', color: '#8de9dc', rgb: '141, 233, 220' },
  searching: { title: 'Searching', color: '#e9c36f', rgb: '233, 195, 111' },
  speaking: { title: 'Speaking', color: '#f4cc78', rgb: '244, 204, 120' },
  stopping: { title: 'Ending session', color: '#dca46f', rgb: '220, 164, 111' },
  error: { title: 'Service unavailable', color: '#ff7f78', rgb: '255, 127, 120' },
}

const PARTICLES = [
  ['8%', '29%', '1.6s', '4.8s'],
  ['13%', '48%', '0.2s', '5.6s'],
  ['20%', '18%', '2.7s', '5.2s'],
  ['27%', '37%', '0.8s', '4.4s'],
  ['34%', '15%', '3.4s', '6.2s'],
  ['39%', '52%', '1.1s', '5.1s'],
  ['44%', '23%', '2.2s', '4.7s'],
  ['51%', '9%', '0.4s', '5.8s'],
  ['57%', '33%', '3.1s', '4.9s'],
  ['63%', '17%', '1.8s', '6.1s'],
  ['68%', '47%', '0.7s', '4.6s'],
  ['74%', '25%', '2.4s', '5.5s'],
  ['81%', '13%', '1.4s', '4.3s'],
  ['87%', '38%', '3.5s', '5.9s'],
  ['93%', '21%', '0.9s', '5.3s'],
] as const

function useVoiceBridge() {
  const [snapshot, setSnapshot] = useState<VoiceSnapshot>(INITIAL_SNAPSHOT)
  const [connected, setConnected] = useState(false)
  const [commandPending, setCommandPending] = useState(false)

  useEffect(() => {
    let active = true
    const source = new EventSource('/api/events')
    const notifyClosing = () => navigator.sendBeacon('/api/client/closed')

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
      const nextSnapshot = (await response.json()) as VoiceSnapshot
      setSnapshot(nextSnapshot)
      return nextSnapshot
    } catch {
      setSnapshot((current) => ({
        ...current,
        state: 'error',
        detail: 'The local voice service is not responding',
        inputLevel: 0,
      }))
      return null
    } finally {
      setCommandPending(false)
    }
  }, [])

  return { snapshot, connected, commandPending, sendCommand }
}

function OrbFilaments({ state, inputLevel }: { state: VoiceState; inputLevel: number }) {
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

    const size = 920
    const center = size / 2
    let frame = 0
    let smoothedLevel = 0

    const draw = (time: number) => {
      const currentState = stateRef.current
      const isListening = currentState === 'listening'
      const targetLevel = isListening ? Math.min(1, Math.max(0, levelRef.current)) : 0
      smoothedLevel += (targetLevel - smoothedLevel) * (targetLevel > smoothedLevel ? 0.38 : 0.09)
      const phase = time * 0.001
      const stateEnergy =
        currentState === 'speaking'
          ? 0.62 + Math.sin(phase * 3.1) * 0.12
          : currentState === 'searching'
            ? 0.42
            : currentState === 'thinking' || currentState === 'starting'
              ? 0.3
              : currentState === 'stopping'
                ? 0.14
                : currentState === 'error'
                  ? 0.08
                  : 0.11
      const reactiveEnergy = isListening ? 0.15 + smoothedLevel * 1.05 : stateEnergy
      const rippleStrength = 3.2 + reactiveEnergy * 17

      context.clearRect(0, 0, size, size)
      context.save()
      context.lineCap = 'round'
      context.lineJoin = 'round'

      const drawStrand = (strandOffset: number, emphasis = false) => {
        const strandPhase = strandOffset * 0.046
        const gradient = context.createLinearGradient(58, center, 862, center)
        gradient.addColorStop(0, emphasis ? 'rgba(255, 218, 139, .92)' : 'rgba(255, 216, 132, .66)')
        gradient.addColorStop(0.19, emphasis ? 'rgba(255, 238, 188, .88)' : 'rgba(255, 235, 179, .58)')
        gradient.addColorStop(0.43, emphasis ? 'rgba(108, 255, 224, .9)' : 'rgba(83, 255, 217, .7)')
        gradient.addColorStop(0.76, emphasis ? 'rgba(83, 255, 218, .88)' : 'rgba(86, 255, 219, .64)')
        gradient.addColorStop(1, emphasis ? 'rgba(238, 200, 116, .64)' : 'rgba(232, 196, 112, .58)')
        context.globalCompositeOperation = emphasis ? 'lighter' : 'source-over'
        context.globalAlpha = emphasis ? 0.66 : 0.5
        context.strokeStyle = gradient
        context.lineWidth = emphasis ? 1.85 : 1.4
        context.shadowBlur = emphasis ? 2.4 : 0
        context.shadowColor = strandOffset < -8 ? 'rgba(246, 205, 119, .38)' : 'rgba(71, 255, 214, .34)'
        context.beginPath()

        for (let point = 0; point <= 360; point += 1) {
          const angle = (point / 360) * Math.PI * 2
          const directionalBulge =
            Math.max(0, -Math.cos(angle)) * 9 + Math.max(0, -Math.sin(angle)) * 7
          const slowShape =
            Math.sin(angle * 2 + 0.72 + phase * 0.12 + strandPhase * 0.05) * 14 +
            Math.sin(angle * 3 - 0.55 - phase * 0.18 - strandPhase * 0.1) * 20 +
            Math.sin(angle * 5 + 1.2 + phase * 0.24 + strandPhase * 0.16) * 8
          const livingRipple =
            Math.sin(angle * 7 - phase * (1.05 + reactiveEnergy) + strandPhase) * rippleStrength +
            Math.sin(angle * 11 + phase * 1.55 - strandPhase * 1.35) * rippleStrength * 0.3
          const threadDrift =
            Math.sin(angle * 3 + strandPhase * 2.6 + phase * 0.28) * strandOffset * 0.12
          const threadWeave =
            Math.sin(angle * 4 + strandPhase * 2.2 + phase * 0.2) * 11 +
            Math.sin(angle * 6 - strandPhase * 1.7 - phase * 0.15) * 5
          const radius =
            320 + strandOffset * 2.6 + directionalBulge + slowShape + livingRipple + threadDrift + threadWeave
          const x = center + Math.cos(angle) * radius * 1.018
          const y = center + Math.sin(angle) * radius * 0.99
          if (point === 0) context.moveTo(x, y)
          else context.lineTo(x, y)
        }
        context.closePath()
        context.stroke()
      }

      for (let strand = 0; strand < 28; strand += 1) {
        drawStrand(strand - 13.5)
      }

      ;[-13, 13].forEach((strandOffset) => drawStrand(strandOffset, true))

      context.restore()
      frame = requestAnimationFrame(draw)
    }

    frame = requestAnimationFrame(draw)
    return () => cancelAnimationFrame(frame)
  }, [])

  return <canvas ref={canvasRef} width={920} height={920} className="orb-filaments" aria-hidden="true" />
}

function AudioWaveform({
  state,
  inputLevel,
  agentMode,
}: {
  state: VoiceState
  inputLevel: number
  agentMode: AgentMode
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

    const width = canvas.width
    const height = canvas.height
    const centerY = height / 2
    let frame = 0
    let smoothedLevel = 0

    const draw = (time: number) => {
      const currentState = stateRef.current
      const targetLevel = currentState === 'listening' ? levelRef.current : 0
      smoothedLevel += (targetLevel - smoothedLevel) * (targetLevel > smoothedLevel ? 0.52 : 0.13)
      if (smoothedLevel < 0.004) smoothedLevel = 0
      const phase = time * 0.001
      const barCount = 92
      const spacing = width / barCount
      const gradient = context.createLinearGradient(0, 0, width, 0)
      if (agentMode === 'company') {
        gradient.addColorStop(0, 'rgba(83, 238, 235, .16)')
        gradient.addColorStop(0.26, 'rgba(90, 249, 244, .78)')
        gradient.addColorStop(0.5, 'rgba(100, 255, 249, 1)')
        gradient.addColorStop(0.76, 'rgba(85, 239, 235, .78)')
        gradient.addColorStop(1, 'rgba(79, 222, 222, .14)')
      } else {
        gradient.addColorStop(0, 'rgba(92, 245, 209, .28)')
        gradient.addColorStop(0.27, 'rgba(100, 255, 217, .94)')
        gradient.addColorStop(0.58, 'rgba(91, 255, 215, 1)')
        gradient.addColorStop(0.78, 'rgba(245, 211, 132, .96)')
        gradient.addColorStop(1, 'rgba(234, 190, 99, .24)')
      }

      context.clearRect(0, 0, width, height)
      context.fillStyle = gradient
      context.shadowBlur = 12
      context.shadowColor = STATE_CONFIG[currentState].color

      for (let index = 0; index < barCount; index += 1) {
        const distance = Math.abs(index - barCount / 2) / (barCount / 2)
        const envelope = 0.42 + Math.pow(1 - distance, 0.85) * 0.58
        let amplitude = 0

        if (currentState === 'listening') {
          amplitude =
            smoothedLevel *
            (0.58 + Math.abs(Math.sin(index * 0.41 + phase * 5.6)) * 0.72) *
            envelope
        } else if (currentState === 'speaking') {
          amplitude =
            Math.abs(
              Math.sin(index * 0.38 + phase * 3.9) * 0.55 +
                Math.sin(index * 0.17 - phase * 5.1) * 0.3,
            ) *
            0.88 *
            envelope
        } else if (currentState === 'thinking' || currentState === 'starting') {
          amplitude = Math.abs(Math.sin(index * 0.29 + phase * 1.8)) * 0.34 * envelope
        } else if (currentState === 'searching') {
          amplitude = Math.abs(Math.sin(index * 0.44 + phase * 3.2)) * 0.48 * envelope
        } else if (currentState === 'stopping') {
          amplitude = Math.abs(Math.sin(index * 0.25 + phase)) * 0.13 * envelope
        } else if (currentState === 'idle') {
          const centerPulse = Math.exp(-Math.pow((index - barCount / 2) / 10.5, 2))
          amplitude =
            (0.08 + Math.abs(Math.sin(index * 0.73 + phase * 0.85)) * 0.7) * centerPulse
        }

        const barHeight = Math.max(2.4, amplitude * height * 0.74)
        const x = index * spacing + spacing * 0.37
        const y = centerY - barHeight / 2
        context.beginPath()
        context.roundRect(x, y, Math.max(1.5, spacing * 0.23), barHeight, 3)
        context.fill()
      }

      context.shadowBlur = 0
      frame = requestAnimationFrame(draw)
    }

    frame = requestAnimationFrame(draw)
    return () => cancelAnimationFrame(frame)
  }, [agentMode])

  return <canvas ref={canvasRef} width={1000} height={116} className="audio-waveform" aria-hidden="true" />
}

function Orb({ state, inputLevel }: { state: VoiceState; inputLevel: number }) {
  const config = STATE_CONFIG[state]
  const active = state !== 'idle' && state !== 'error'
  const reactiveLevel = state === 'listening' ? Math.min(1, Math.max(0, inputLevel)) : 0

  return (
    <div
      className={`ai-orb ${active ? 'ai-orb-active' : ''} ai-orb-${state}`}
      style={
        {
          '--state-color': config.color,
          '--state-rgb': config.rgb,
          '--audio-level': reactiveLevel,
        } as React.CSSProperties
      }
      aria-hidden="true"
    >
      <div className="orbital-rings">
        <i />
        <i />
        <i />
        <i />
      </div>
      <OrbFilaments state={state} inputLevel={inputLevel} />
      <div className="orb-halo" />
      <div className="orb-core">
        <div className="orb-sheen" />
        <div className="orb-eyes">
          <span />
          <span />
        </div>
      </div>
    </div>
  )
}

function SaudiBackdrop() {
  return (
    <div className="saudi-backdrop" aria-hidden="true">
      <div className="star-field">
        {PARTICLES.map(([left, top, delay, duration], index) => (
          <i
            key={`${left}-${top}`}
            className={index % 4 === 0 ? 'star star-gold' : 'star'}
            style={{ left, top, animationDelay: delay, animationDuration: duration }}
          />
        ))}
      </div>
    </div>
  )
}

function CompanyBackdrop() {
  return (
    <div className="company-backdrop" aria-hidden="true">
      <div className="company-hud">
        <BarChart3 />
        <PieChart />
        <Users />
      </div>
      <div className="company-plinth">
        <span className="company-wordmark">
          <span>Turn</span><b>B</b>
        </span>
        <span className="company-tagline">
          Consult D5<sup>TM</sup>
        </span>
      </div>
    </div>
  )
}

function AgentSwitcher({
  value,
  onChange,
  disabled,
}: {
  value: AgentMode
  onChange: (mode: AgentMode) => void
  disabled: boolean
}) {
  return (
    <nav className="agent-switcher" aria-label="Choose an assistant">
      <button
        type="button"
        className={value === 'saudi' ? 'active' : ''}
        aria-pressed={value === 'saudi'}
        disabled={disabled}
        onClick={() => onChange('saudi')}
      >
        Saudi Agent
      </button>
      <button
        type="button"
        className={value === 'company' ? 'active' : ''}
        aria-pressed={value === 'company'}
        disabled={disabled}
        onClick={() => onChange('company')}
      >
        Company Agent
      </button>
    </nav>
  )
}

function SubtitlePanel({ snapshot }: { snapshot: VoiceSnapshot }) {
  const textRef = useRef<HTMLParagraphElement>(null)
  const hasSubtitle = Boolean(snapshot.subtitleText)
  const isArabic = snapshot.subtitleLocale?.toLowerCase().startsWith('ar') ?? false

  useEffect(() => {
    const element = textRef.current
    if (element) element.scrollTop = element.scrollHeight
  }, [snapshot.subtitleText])

  return (
    <div className={`subtitle-panel ${hasSubtitle ? 'subtitle-panel-visible' : ''}`}>
      {hasSubtitle ? (
        <div
          className={`subtitle-copy subtitle-copy-${snapshot.subtitleSpeaker ?? 'assistant'}`}
          lang={snapshot.subtitleLocale ?? undefined}
          dir={isArabic ? 'rtl' : 'ltr'}
          key={`${snapshot.subtitleSpeaker}-${snapshot.subtitleLocale}`}
        >
          <span className="subtitle-context">
            {snapshot.subtitleSpeaker === 'user' ? 'You said' : 'Assistant'}
          </span>
          <div className="subtitle-quotation">
            <span className="subtitle-quote" aria-hidden="true">“</span>
            <p ref={textRef}>{snapshot.subtitleText}</p>
            <span className="subtitle-quote subtitle-quote-close" aria-hidden="true">”</span>
          </div>
        </div>
      ) : (
        <p className="status-detail">{snapshot.state === 'listening' ? 'Speak now…' : snapshot.detail}</p>
      )}
    </div>
  )
}

function App() {
  const { snapshot, connected, commandPending, sendCommand } = useVoiceBridge()
  const [agentMode, setAgentMode] = useState<AgentMode>(storedAgentMode)
  const [agentSwitchPending, setAgentSwitchPending] = useState(false)
  const baseConfig = STATE_CONFIG[snapshot.state]
  const config =
    agentMode === 'company' && snapshot.state !== 'error'
      ? { ...baseConfig, color: '#62f5f0', rgb: '98, 245, 240' }
      : baseConfig
  const interactionPending = commandPending || agentSwitchPending
  const startDisabled =
    interactionPending || !snapshot.ready || snapshot.sessionActive || snapshot.state === 'starting'
  const stopDisabled = interactionPending || !snapshot.sessionActive || snapshot.state === 'stopping'

  const switchAgent = useCallback(
    async (nextMode: AgentMode) => {
      if (nextMode === agentMode || interactionPending) return

      setAgentSwitchPending(true)
      setAgentMode(nextMode)
      try {
        window.localStorage.setItem(AGENT_MODE_STORAGE_KEY, nextMode)
      } catch {
        // The selected mode still works for this page if storage is unavailable.
      }

      await sendCommand('stop')
      setAgentSwitchPending(false)
    },
    [agentMode, interactionPending, sendCommand],
  )

  return (
    <main
      className={`app-shell mode-${agentMode} state-${snapshot.state}`}
      style={{ '--state-color': config.color, '--state-rgb': config.rgb } as React.CSSProperties}
    >
      {agentMode === 'saudi' ? <SaudiBackdrop /> : <CompanyBackdrop />}
      <AgentSwitcher
        value={agentMode}
        onChange={(mode) => void switchAgent(mode)}
        disabled={interactionPending}
      />
      <span className="sr-only" title={snapshot.provider}>
        {connected ? 'Voice system connected' : 'Connecting voice system'}
      </span>
      <span className="sr-only" aria-live="polite">
        {agentMode === 'saudi' ? 'Saudi Agent selected' : 'Company Agent selected'}
      </span>

      <section className="voice-stage" aria-live="polite">
        <Orb state={snapshot.state} inputLevel={snapshot.inputLevel} />

        <div className="status-block" key={snapshot.state}>
          <div className="status-ornament" aria-hidden="true">✦</div>
          <h1>{config.title}</h1>
        </div>

        <SubtitlePanel snapshot={snapshot} />

        <AudioWaveform
          state={snapshot.state}
          inputLevel={snapshot.inputLevel}
          agentMode={agentMode}
        />

        <div className="controls">
          <button
            className="control control-start"
            type="button"
            disabled={startDisabled}
            onClick={() => void sendCommand('start')}
            aria-label="Start listening"
          >
            <span className="control-surface microphone-glyph" aria-hidden="true">
              <span className="control-ring" />
              <Mic size={39} strokeWidth={1.55} />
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
            <span className="control-surface stop-glyph" aria-hidden="true">
              <Square size={21} strokeWidth={1.5} fill="currentColor" />
            </span>
            <span className="control-label">End session</span>
          </button>
        </div>
      </section>
    </main>
  )
}

export default App
