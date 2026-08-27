import { useCallback, useEffect, useRef, useState } from 'react'
import { Mic, Square } from 'lucide-react'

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
  revision: number
  state: VoiceState
  detail: string
  subtitle: string
  provider: string
  inputLevel: number
  sessionActive: boolean
  ready: boolean
  latency: Record<string, LatencyMetric>
}

interface LatencyMetric {
  label: string
  last: number | null
  count: number
  p50: number
  p95: number
}

interface StateConfig {
  title: string
  color: string
  rgb: string
}

const INITIAL_SNAPSHOT: VoiceSnapshot = {
  revision: 0,
  state: 'idle',
  detail: 'Select Start to begin a voice session',
  subtitle: '',
  provider: 'Voice services not started',
  inputLevel: 0,
  sessionActive: false,
  ready: false,
  latency: {},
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

const BROWSER_VAD_RMS_THRESHOLD = 0.015
const BROWSER_VAD_SILENCE_MS = 950

function useVoiceBridge() {
  const [snapshot, setSnapshot] = useState<VoiceSnapshot>(INITIAL_SNAPSHOT)
  const [connected, setConnected] = useState(false)
  const [commandPending, setCommandPending] = useState(false)
  const sessionIdRef = useRef(crypto.randomUUID())
  const peerRef = useRef<RTCPeerConnection | null>(null)
  const mediaRef = useRef<MediaStream | null>(null)
  const dataChannelRef = useRef<RTCDataChannel | null>(null)
  const responseAbortRef = useRef<AbortController | null>(null)
  const audioContextRef = useRef<AudioContext | null>(null)
  const activeSourceRef = useRef<AudioBufferSourceNode | null>(null)
  const analyserFrameRef = useRef(0)
  const processingRef = useRef(false)
  const activeRef = useRef(false)
  const partialsRef = useRef(new Map<string, string>())
  const speechDetectedRef = useRef(false)
  const silenceStartedRef = useRef(0)

  const updateSnapshot = useCallback((changes: Partial<VoiceSnapshot>) => {
    setSnapshot((current) => ({
      ...current,
      ...changes,
      revision: current.revision + 1,
    }))
  }, [])

  const responseError = async (response: Response) => {
    try {
      const payload = (await response.json()) as { detail?: string; error?: string }
      return payload.detail || payload.error || `Request failed (${response.status})`
    } catch {
      return `Request failed (${response.status})`
    }
  }

  const setMicrophoneEnabled = useCallback((enabled: boolean) => {
    mediaRef.current?.getAudioTracks().forEach((track) => {
      track.enabled = enabled
    })
  }, [])

  // iOS Safari only unlocks audio output inside a user gesture, so the context is
  // created and resumed on the Start tap and then reused for every spoken chunk.
  const ensureAudioContext = useCallback(() => {
    if (!audioContextRef.current || audioContextRef.current.state === 'closed') {
      const Ctor =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
      audioContextRef.current = new Ctor()
    }
    const context = audioContextRef.current
    if (context.state === 'suspended') void context.resume()
    const session = (navigator as unknown as { audioSession?: { type: string } }).audioSession
    // Keep playback on the loudspeaker instead of the iOS earpiece receiver.
    if (session) session.type = 'play-and-record'
    return context
  }, [])

  const playAudio = useCallback(
    (encodedAudio: string, _mimeType: string, subtitle: string) =>
      new Promise<void>((resolve, reject) => {
        if (!activeRef.current) {
          resolve()
          return
        }
        const context = audioContextRef.current
        if (!context || context.state === 'closed') {
          reject(new Error('The audio output was not started'))
          return
        }
        const binary = atob(encodedAudio)
        const bytes = new Uint8Array(binary.length)
        for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index)
        updateSnapshot({
          state: 'speaking',
          detail: 'Playing the response',
          subtitle,
          inputLevel: 0,
        })
        void context.resume().catch(() => undefined)
        // Callback form: the oldest WebKit builds never shipped the promise form.
        context.decodeAudioData(
          bytes.buffer,
          (buffer) => {
            if (!activeRef.current || context.state === 'closed') {
              resolve()
              return
            }
            const source = context.createBufferSource()
            source.buffer = buffer
            source.connect(context.destination)
            source.onended = () => {
              if (activeSourceRef.current === source) activeSourceRef.current = null
              resolve()
            }
            activeSourceRef.current = source
            source.start()
          },
          () => reject(new Error('The synthesized audio could not be decoded')),
        )
      }),
    [updateSnapshot],
  )

  const finishListeningTurn = useCallback(() => {
    processingRef.current = false
    if (!activeRef.current) return
    setMicrophoneEnabled(true)
    updateSnapshot({
      state: 'listening',
      detail: 'Speak naturally',
      subtitle: '',
      inputLevel: 0,
    })
  }, [setMicrophoneEnabled, updateSnapshot])

  const processTranscript = useCallback(
    async (transcript: string) => {
      transcript = transcript.trim()
      if (!transcript || !activeRef.current || processingRef.current) return
      processingRef.current = true
      setMicrophoneEnabled(false)
      updateSnapshot({
        state: 'thinking',
        detail: 'Preparing a response',
        subtitle: transcript,
        inputLevel: 0,
      })

      const controller = new AbortController()
      responseAbortRef.current = controller
      let playback = Promise.resolve()
      try {
        const response = await fetch('/api/respond', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ sessionId: sessionIdRef.current, transcript }),
          signal: controller.signal,
        })
        if (!response.ok) throw new Error(await responseError(response))
        if (!response.body) throw new Error('The response stream was empty')

        const reader = response.body.getReader()
        const decoder = new TextDecoder()
        let buffered = ''
        let completed = false
        while (true) {
          const { value, done } = await reader.read()
          buffered += decoder.decode(value, { stream: !done })
          const lines = buffered.split('\n')
          buffered = lines.pop() || ''
          for (const line of lines) {
            if (!line.trim()) continue
            const event = JSON.parse(line) as {
              type: string
              state?: VoiceState
              detail?: string
              audio?: string
              mimeType?: string
              subtitle?: string
              message?: string
            }
            if (event.type === 'state' && event.state) {
              updateSnapshot({
                state: event.state,
                detail: event.detail || '',
                ...(event.subtitle !== undefined ? { subtitle: event.subtitle } : {}),
              })
            } else if (event.type === 'audio' && event.audio) {
              playback = playback.then(() =>
                playAudio(event.audio!, event.mimeType || 'audio/mpeg', event.subtitle || ''),
              )
            } else if (event.type === 'complete') {
              completed = true
            } else if (event.type === 'error') {
              throw new Error(event.message || 'The assistant could not complete the response')
            }
          }
          if (done) break
        }
        await playback
        if (!completed && activeRef.current) throw new Error('The response ended unexpectedly')
        finishListeningTurn()
      } catch (error) {
        if (controller.signal.aborted || !activeRef.current) return
        processingRef.current = false
        // The turn failed, but the session is still live: unmute so the next
        // question is heard instead of silently dropped.
        setMicrophoneEnabled(true)
        updateSnapshot({
          state: 'error',
          detail: error instanceof Error ? error.message : 'The voice service failed',
          inputLevel: 0,
        })
      } finally {
        if (responseAbortRef.current === controller) responseAbortRef.current = null
      }
    },
    [finishListeningTurn, playAudio, setMicrophoneEnabled, updateSnapshot],
  )

  const startLevelMeter = useCallback(
    (stream: MediaStream) => {
      const context = ensureAudioContext()
      const source = context.createMediaStreamSource(stream)
      const analyser = context.createAnalyser()
      analyser.fftSize = 512
      analyser.smoothingTimeConstant = 0.45
      source.connect(analyser)
      const samples = new Float32Array(analyser.fftSize)
      const measure = () => {
        analyser.getFloatTimeDomainData(samples)
        let sum = 0
        for (const sample of samples) sum += sample * sample
        const rms = Math.sqrt(sum / samples.length)
        if (activeRef.current && !processingRef.current) {
          if (rms >= BROWSER_VAD_RMS_THRESHOLD) {
            speechDetectedRef.current = true
            silenceStartedRef.current = 0
          } else if (speechDetectedRef.current) {
            if (!silenceStartedRef.current) silenceStartedRef.current = performance.now()
            const channel = dataChannelRef.current
            if (
              performance.now() - silenceStartedRef.current >= BROWSER_VAD_SILENCE_MS &&
              channel?.readyState === 'open'
            ) {
              channel.send(JSON.stringify({ type: 'input_audio_buffer.commit' }))
              speechDetectedRef.current = false
              silenceStartedRef.current = 0
            }
          }
        }
        const level = activeRef.current && !processingRef.current ? Math.min(1, rms / 0.12) : 0
        setSnapshot((current) =>
          current.state === 'listening' && Math.abs(current.inputLevel - level) > 0.01
            ? { ...current, inputLevel: level, revision: current.revision + 1 }
            : current,
        )
        analyserFrameRef.current = requestAnimationFrame(measure)
      }
      analyserFrameRef.current = requestAnimationFrame(measure)
    },
    [ensureAudioContext],
  )

  const stopLocalMedia = useCallback(() => {
    responseAbortRef.current?.abort()
    responseAbortRef.current = null
    try {
      activeSourceRef.current?.stop()
    } catch {
      // The node had already finished playing.
    }
    activeSourceRef.current = null
    if (analyserFrameRef.current) cancelAnimationFrame(analyserFrameRef.current)
    analyserFrameRef.current = 0
    void audioContextRef.current?.close().catch(() => undefined)
    audioContextRef.current = null
    dataChannelRef.current?.close()
    dataChannelRef.current = null
    peerRef.current?.close()
    peerRef.current = null
    mediaRef.current?.getTracks().forEach((track) => track.stop())
    mediaRef.current = null
    partialsRef.current.clear()
    speechDetectedRef.current = false
    silenceStartedRef.current = 0
    processingRef.current = false
  }, [])

  useEffect(() => {
    let mounted = true
    const endSessionOnPageExit = () => {
      if (!activeRef.current) return
      activeRef.current = false
      const body = new Blob([JSON.stringify({ sessionId: sessionIdRef.current })], {
        type: 'application/json',
      })
      navigator.sendBeacon('/api/session/stop', body)
    }
    window.addEventListener('pagehide', endSessionOnPageExit)
    void fetch('/health/ready')
      .then((response) => {
        if (!response.ok) throw new Error('Voice services are not configured')
        if (mounted) {
          setConnected(true)
          updateSnapshot({ ready: true, provider: 'Azure browser voice services' })
        }
      })
      .catch(() => {
        if (mounted) setConnected(false)
      })

    return () => {
      mounted = false
      window.removeEventListener('pagehide', endSessionOnPageExit)
      activeRef.current = false
      stopLocalMedia()
    }
  }, [stopLocalMedia, updateSnapshot])

  const sendCommand = useCallback(async (command: 'start' | 'stop') => {
    setCommandPending(true)
    try {
      if (command === 'stop') {
        activeRef.current = false
        updateSnapshot({ state: 'stopping', detail: 'Ending the current session', inputLevel: 0 })
        stopLocalMedia()
        await fetch('/api/session/stop', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ sessionId: sessionIdRef.current }),
          keepalive: true,
        })
        updateSnapshot({
          state: 'idle',
          detail: 'Select Start to begin a voice session',
          subtitle: '',
          inputLevel: 0,
          sessionActive: false,
        })
        return
      }

      // Must stay above the first await: iOS only grants audio output while the
      // click gesture is still active.
      ensureAudioContext()

      updateSnapshot({ state: 'starting', detail: 'Requesting microphone access' })
      const startResponse = await fetch('/api/session/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sessionId: sessionIdRef.current }),
      })
      if (!startResponse.ok) throw new Error(await responseError(startResponse))
      const started = (await startResponse.json()) as { provider: string }

      const media = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
        video: false,
      })
      mediaRef.current = media
      startLevelMeter(media)
      const peer = new RTCPeerConnection()
      peerRef.current = peer
      peer.addTrack(media.getAudioTracks()[0], media)
      const channel = peer.createDataChannel('oai-events')
      dataChannelRef.current = channel
      channel.onmessage = (message) => {
        try {
          const event = JSON.parse(message.data) as {
            type: string
            item_id?: string
            delta?: string
            transcript?: string
            error?: { message?: string }
          }
          const itemId = event.item_id || 'current'
          if (event.type === 'conversation.item.input_audio_transcription.delta') {
            const partial = `${partialsRef.current.get(itemId) || ''}${event.delta || ''}`
            partialsRef.current.set(itemId, partial)
            if (!processingRef.current) updateSnapshot({ subtitle: partial })
          } else if (event.type === 'conversation.item.input_audio_transcription.completed') {
            partialsRef.current.delete(itemId)
            void processTranscript(event.transcript || '')
          } else if (event.type === 'error') {
            throw new Error(event.error?.message || 'Realtime transcription failed')
          }
        } catch (error) {
          updateSnapshot({
            state: 'error',
            detail: error instanceof Error ? error.message : 'Realtime transcription failed',
            inputLevel: 0,
          })
        }
      }

      const offer = await peer.createOffer()
      await peer.setLocalDescription(offer)
      const negotiation = await fetch('/api/realtime/session', {
        method: 'POST',
        headers: { 'Content-Type': 'application/sdp', 'X-Session-Id': sessionIdRef.current },
        body: offer.sdp,
      })
      if (!negotiation.ok) throw new Error(await responseError(negotiation))
      await peer.setRemoteDescription({ type: 'answer', sdp: await negotiation.text() })
      activeRef.current = true
      updateSnapshot({
        state: 'listening',
        detail: 'Speak naturally',
        subtitle: '',
        provider: started.provider,
        inputLevel: 0,
        sessionActive: true,
      })
    } catch (error) {
      activeRef.current = false
      stopLocalMedia()
      void fetch('/api/session/stop', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sessionId: sessionIdRef.current }),
        keepalive: true,
      })
      updateSnapshot({
        state: 'error',
        detail: error instanceof Error ? error.message : 'The cloud voice service is not responding',
        inputLevel: 0,
        sessionActive: false,
      })
    } finally {
      setCommandPending(false)
    }
  }, [ensureAudioContext, processTranscript, startLevelMeter, stopLocalMedia, updateSnapshot])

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

function AudioWaveform({ state, inputLevel }: { state: VoiceState; inputLevel: number }) {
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
      gradient.addColorStop(0, 'rgba(92, 245, 209, .28)')
      gradient.addColorStop(0.27, 'rgba(100, 255, 217, .94)')
      gradient.addColorStop(0.58, 'rgba(91, 255, 215, 1)')
      gradient.addColorStop(0.78, 'rgba(245, 211, 132, .96)')
      gradient.addColorStop(1, 'rgba(234, 190, 99, .24)')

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
        } else if (currentState === 'idle') {
          const idleBreath = 0.5 + Math.sin(phase * 1.45) * 0.5
          amplitude =
            (0.055 + Math.abs(Math.sin(index * 0.31 + phase * 0.9)) * 0.17) *
            (0.55 + idleBreath * 0.45) *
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
  }, [])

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

function App() {
  const { snapshot, connected, commandPending, sendCommand } = useVoiceBridge()
  const config = STATE_CONFIG[snapshot.state]
  const startDisabled =
    commandPending || !snapshot.ready || snapshot.sessionActive || snapshot.state === 'starting'
  const stopDisabled = commandPending || !snapshot.sessionActive || snapshot.state === 'stopping'

  return (
    <main
      className={`app-shell state-${snapshot.state}`}
      style={{ '--state-color': config.color, '--state-rgb': config.rgb } as React.CSSProperties}
    >
      <SaudiBackdrop />
      <span className="sr-only" title={snapshot.provider}>
        {connected ? 'Voice system connected' : 'Connecting voice system'}
      </span>
      <span className="sr-only" role="status">
        {snapshot.detail}
      </span>

      <section className="voice-stage" aria-live="polite">
        <Orb state={snapshot.state} inputLevel={snapshot.inputLevel} />

        <div className="status-block" key={snapshot.state}>
          <div className="status-ornament" aria-hidden="true">✦</div>
          <h1>{config.title}</h1>
          {snapshot.state === 'error' && snapshot.detail ? (
            <p className="status-reason">{snapshot.detail}</p>
          ) : null}
          <p className="live-subtitle" dir="auto">
            {snapshot.subtitle}
          </p>
        </div>

        <AudioWaveform state={snapshot.state} inputLevel={snapshot.inputLevel} />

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
