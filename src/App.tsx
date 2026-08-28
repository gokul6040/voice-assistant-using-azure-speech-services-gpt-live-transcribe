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

interface GreetingAudio {
  audio: string
  mimeType: string
  subtitle: string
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
  idle: { title: 'Sleeping', color: '#63f4d0', rgb: '99, 244, 208' },
  starting: { title: 'Waking up!', color: '#f2cf83', rgb: '242, 207, 131' },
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
const DATA_CHANNEL_OPEN_TIMEOUT_MS = 12_000
const SUBTITLE_PAGE_MAX_CHARACTERS = 88

function paginateSubtitle(text: string, maxCharacters = SUBTITLE_PAGE_MAX_CHARACTERS) {
  const normalized = text.replace(/\s+/g, ' ').trim()
  if (!normalized) return ['']
  if (normalized.length <= maxCharacters) return [normalized]

  const pages: string[] = []
  let current = ''
  for (const word of normalized.split(' ')) {
    const candidate = current ? `${current} ${word}` : word
    if (candidate.length <= maxCharacters) {
      current = candidate
      continue
    }
    if (current) pages.push(current)
    current = word
  }
  if (current) pages.push(current)
  return pages
}

// Configure WebKit's audio category before capture changes it implicitly. Android
// ignores this API. The greeting still waits until capture and WebRTC are ready,
// because both mobile engines may switch their physical output route during setup.
function prepareInteractiveAudioSession() {
  const session = (navigator as unknown as { audioSession?: { type: string } }).audioSession
  if (!session) return
  try {
    session.type = 'play-and-record'
  } catch {
    // Older/embedded WebKit builds may expose a read-only partial implementation.
  }
}

function resetInteractiveAudioSession() {
  const session = (navigator as unknown as { audioSession?: { type: string } }).audioSession
  if (!session) return
  // WebKit can retain the voice-call route after the last microphone track stops.
  // Passing through playback before auto makes it re-evaluate the normal route.
  try {
    session.type = 'playback'
    session.type = 'auto'
  } catch {
    // No-op on partial Audio Session API implementations.
  }
}

function waitForDataChannelOpen(channel: RTCDataChannel) {
  if (channel.readyState === 'open') return Promise.resolve()
  if (channel.readyState === 'closing' || channel.readyState === 'closed') {
    return Promise.reject(new Error('The voice connection closed before it was ready'))
  }
  return new Promise<void>((resolve, reject) => {
    const timer = window.setTimeout(
      () => finish(new Error('The voice connection did not become ready in time')),
      DATA_CHANNEL_OPEN_TIMEOUT_MS,
    )
    const cleanup = () => {
      window.clearTimeout(timer)
      channel.removeEventListener('open', onOpen)
      channel.removeEventListener('close', onClose)
      channel.removeEventListener('error', onError)
    }
    const finish = (error?: Error) => {
      cleanup()
      if (error) reject(error)
      else resolve()
    }
    const onOpen = () => finish()
    const onClose = () => finish(new Error('The voice connection closed before it was ready'))
    const onError = () => finish(new Error('The voice connection failed while starting'))
    channel.addEventListener('open', onOpen)
    channel.addEventListener('close', onClose)
    channel.addEventListener('error', onError)
  })
}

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
  const microphoneSourceRef = useRef<MediaStreamAudioSourceNode | null>(null)
  const analyserRef = useRef<AnalyserNode | null>(null)
  const analyserFrameRef = useRef(0)
  const processingRef = useRef(false)
  const acceptingSpeechRef = useRef(false)
  const activeRef = useRef(false)
  const audioEpochRef = useRef(0)
  const partialsRef = useRef(new Map<string, string>())
  const speechDetectedRef = useRef(false)
  const silenceStartedRef = useRef(0)
  const greetingRef = useRef<GreetingAudio | null>(null)
  const greetingPromiseRef = useRef<Promise<GreetingAudio> | null>(null)
  // Bumped by every start/stop tap so an in-flight start can tell that it has
  // been superseded and must not resurrect the microphone or the audio context.
  const runIdRef = useRef(0)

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

  // Mobile networks stall silently. Without a deadline a hung request leaves the
  // start flow waiting forever with no error and no way out.
  const fetchWithTimeout = useCallback(
    async (input: string, init: RequestInit = {}, ms = 15_000) => {
      const controller = new AbortController()
      const timer = window.setTimeout(() => controller.abort(), ms)
      try {
        return await fetch(input, { ...init, signal: controller.signal })
      } catch (error) {
        if (controller.signal.aborted) throw new Error('The request timed out. Check your connection.')
        throw error
      } finally {
        window.clearTimeout(timer)
      }
    },
    [],
  )

  const loadGreeting = useCallback(() => {
    if (greetingRef.current) return Promise.resolve(greetingRef.current)
    if (greetingPromiseRef.current) return greetingPromiseRef.current
    const request = fetchWithTimeout('/api/session/greeting', { method: 'POST' }, 20_000)
      .then(async (response) => {
        if (!response.ok) throw new Error(`Greeting request failed (${response.status})`)
        const greeting = (await response.json()) as GreetingAudio
        greetingRef.current = greeting
        return greeting
      })
      .finally(() => {
        greetingPromiseRef.current = null
      })
    greetingPromiseRef.current = request
    return request
  }, [fetchWithTimeout])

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
    prepareInteractiveAudioSession()
    // This function is called synchronously from the Start button. Resume and
    // start a silent source while iOS still considers that tap active, then keep
    // this same context for every welcome/answer and every later Start.
    try {
      void Promise.resolve(context.resume()).catch(() => undefined)
      const unlock = context.createBufferSource()
      unlock.buffer = context.createBuffer(1, 1, context.sampleRate)
      unlock.connect(context.destination)
      unlock.start(0)
    } catch {
      // Older WebKit can report running before accepting a zero-length primer.
      // The real route primer below verifies the context once capture is ready.
    }
    return context
  }, [])

  const primeAudioOutput = useCallback(
    () =>
      new Promise<void>((resolve, reject) => {
        const context = audioContextRef.current
        if (!context || context.state === 'closed') {
          reject(new Error('The audio output was not started'))
          return
        }
        const audioEpoch = audioEpochRef.current
        let settled = false
        let timer = window.setTimeout(
          () => finish(new Error('The audio output did not become ready')),
          1_500,
        )
        let source: AudioBufferSourceNode | null = null
        const cleanup = () => {
          if (timer) window.clearTimeout(timer)
          timer = 0
          if (source && activeSourceRef.current === source) activeSourceRef.current = null
          source = null
        }
        const finish = (error?: Error) => {
          if (settled) return
          settled = true
          cleanup()
          if (error) reject(error)
          else resolve()
        }
        let resumed: Promise<unknown>
        try {
          resumed = Promise.resolve(context.resume())
        } catch {
          resumed = Promise.resolve()
        }
        void resumed
          .catch(() => undefined)
          .then(() => {
            if (
              settled ||
              !activeRef.current ||
              audioEpochRef.current !== audioEpoch ||
              context.state === 'closed'
            ) {
              finish()
              return
            }
            try {
              // Give the final mobile communication route a short inaudible run
              // before the first spoken sample. This absorbs the route transition
              // that was clipping the middle/start of the welcome on phones.
              source = context.createBufferSource()
              source.buffer = context.createBuffer(1, Math.ceil(context.sampleRate * 0.18), context.sampleRate)
              source.connect(context.destination)
              source.onended = () => finish()
              activeSourceRef.current = source
              source.start()
            } catch {
              finish(new Error('The audio output could not be prepared'))
            }
          })
      }),
    [],
  )

  const playAudio = useCallback(
    (encodedAudio: string, _mimeType: string, subtitle: string, announceSpeaking = true) =>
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
        const audioEpoch = audioEpochRef.current
        const cancelled = () =>
          !activeRef.current || audioEpochRef.current !== audioEpoch || context.state === 'closed'
        const binary = atob(encodedAudio)
        const bytes = new Uint8Array(binary.length)
        for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index)
        const subtitlePages = paginateSubtitle(subtitle)
        updateSnapshot({
          ...(announceSpeaking ? { state: 'speaking' as VoiceState, detail: 'Playing the response' } : {}),
          subtitle: subtitlePages[0],
          inputLevel: 0,
        })
        let settled = false
        let watchdog = 0
        let playing: AudioBufferSourceNode | null = null
        const subtitleTimers: number[] = []
        const clearWatchdog = () => {
          if (watchdog) window.clearTimeout(watchdog)
          watchdog = 0
        }
        const clearSubtitleTimers = () => {
          for (const timer of subtitleTimers) window.clearTimeout(timer)
          subtitleTimers.length = 0
        }
        const finish = () => {
          if (settled) return
          settled = true
          clearWatchdog()
          clearSubtitleTimers()
          // Stop a source whose clock stalled, otherwise a later resume replays
          // this chunk on top of the one the caller has already moved on to.
          if (playing) {
            try {
              playing.stop()
            } catch {
              // It had already finished on its own.
            }
            if (activeSourceRef.current === playing) activeSourceRef.current = null
            playing = null
          }
          resolve()
        }
        const fail = (error: Error) => {
          if (settled) return
          settled = true
          clearWatchdog()
          clearSubtitleTimers()
          if (playing) {
            try {
              playing.stop()
            } catch {
              // It may have ended while the failure was being handled.
            }
            if (activeSourceRef.current === playing) activeSourceRef.current = null
            playing = null
          }
          reject(error)
        }
        // Armed BEFORE the two legs that can stall. Neither resume() nor
        // decodeAudioData is guaranteed to settle on a context that WebKit or
        // Android has interrupted, and the start flow awaits this promise, so
        // arming only after decode (as this did) left the freeze reachable.
        watchdog = window.setTimeout(
          () => fail(new Error('The audio output did not start in time')),
          6_000,
        )
        // Resume before scheduling: an Android audio-route change (the one the
        // microphone capture triggers) can leave the context suspended, and a
        // suspended context never advances its clock, so onended never fires.
        // Older WebKit returns undefined here instead of a promise.
        let resumed: Promise<unknown>
        try {
          resumed = Promise.resolve(context.resume())
        } catch {
          resumed = Promise.resolve()
        }
        void resumed
          .catch(() => undefined)
          .then(() => {
            if (settled) return
            // Callback form: the oldest WebKit builds never shipped the promise form.
            context.decodeAudioData(
              bytes.buffer,
              (buffer) => {
                // The startup watchdog may already have resolved this promise
                // while decode was still in flight. Without this the caller has
                // moved on and unmuted the microphone, and source.start() below
                // would speak an abandoned chunk over a live session - and the
                // watchdog it arms cannot stop it, because finish() early-returns
                // on settled.
                if (settled) return
                if (cancelled()) {
                  finish()
                  return
                }
                try {
                  const source = context.createBufferSource()
                  source.buffer = buffer
                  source.connect(context.destination)
                  source.onended = finish
                  activeSourceRef.current = source
                  playing = source
                  source.start()
                  if (subtitlePages.length > 1) {
                    const totalCharacters = subtitlePages.reduce(
                      (total, page) => total + page.length,
                      0,
                    )
                    let precedingCharacters = subtitlePages[0].length
                    for (let index = 1; index < subtitlePages.length; index += 1) {
                      const delay =
                        buffer.duration * 1000 * (precedingCharacters / totalCharacters)
                      subtitleTimers.push(
                        window.setTimeout(() => {
                          if (!settled && !cancelled()) {
                            updateSnapshot({ subtitle: subtitlePages[index] })
                          }
                        }, delay),
                      )
                      precedingCharacters += subtitlePages[index].length
                    }
                  }
                  // Decode is done, so swap the startup ceiling for one that
                  // matches the real clip length.
                  clearWatchdog()
                  watchdog = window.setTimeout(finish, buffer.duration * 1000 + 2000)
                } catch {
                  fail(new Error('The synthesized audio could not be started'))
                }
              },
              () => fail(new Error('The synthesized audio could not be decoded')),
            )
          })
      }),
    [updateSnapshot],
  )

  const finishListeningTurn = useCallback(() => {
    processingRef.current = false
    if (!activeRef.current) return
    setMicrophoneEnabled(true)
    acceptingSpeechRef.current = true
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
      acceptingSpeechRef.current = false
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
        acceptingSpeechRef.current = true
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
      // Reuse only the context unlocked by the Start tap. Creating one here runs
      // outside the gesture, and Android Chrome would leave it permanently muted.
      const context = audioContextRef.current
      if (!context || context.state === 'closed') return
      const source = context.createMediaStreamSource(stream)
      const analyser = context.createAnalyser()
      microphoneSourceRef.current?.disconnect()
      analyserRef.current?.disconnect()
      microphoneSourceRef.current = source
      analyserRef.current = analyser
      analyser.fftSize = 512
      analyser.smoothingTimeConstant = 0.45
      source.connect(analyser)
      const samples = new Float32Array(analyser.fftSize)
      const measure = () => {
        analyser.getFloatTimeDomainData(samples)
        let sum = 0
        for (const sample of samples) sum += sample * sample
        const rms = Math.sqrt(sum / samples.length)
        if (activeRef.current && acceptingSpeechRef.current && !processingRef.current) {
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
    [],
  )

  const stopLocalMedia = useCallback(() => {
    // Invalidate decoded-but-not-yet-started callbacks from the previous run.
    audioEpochRef.current += 1
    acceptingSpeechRef.current = false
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
    microphoneSourceRef.current?.disconnect()
    microphoneSourceRef.current = null
    analyserRef.current?.disconnect()
    analyserRef.current = null
    dataChannelRef.current?.close()
    dataChannelRef.current = null
    peerRef.current?.close()
    peerRef.current = null
    mediaRef.current?.getTracks().forEach((track) => track.stop())
    mediaRef.current = null
    resetInteractiveAudioSession()
    partialsRef.current.clear()
    speechDetectedRef.current = false
    silenceStartedRef.current = 0
    processingRef.current = false
  }, [])

  const closeAudioOutput = useCallback(() => {
    const context = audioContextRef.current
    audioContextRef.current = null
    if (context && context.state !== 'closed') void context.close().catch(() => undefined)
  }, [])

  useEffect(() => {
    let mounted = true
    const endSessionOnPageExit = () => {
      if (!activeRef.current) return
      // pagehide also fires when the page enters the back/forward cache, so the
      // page may well come back. Previously this stopped the session server-side
      // but left the mic, the peer connection and the UI untouched, so a restore
      // showed a live-looking 'Listening' session that could never answer.
      runIdRef.current += 1
      activeRef.current = false
      const endingSessionId = sessionIdRef.current
      sessionIdRef.current = crypto.randomUUID()
      stopLocalMedia()
      const body = new Blob([JSON.stringify({ sessionId: endingSessionId })], {
        type: 'application/json',
      })
      navigator.sendBeacon('/api/session/stop', body)
      updateSnapshot({
        state: 'idle',
        detail: 'Select Start to begin a voice session',
        subtitle: '',
        inputLevel: 0,
        sessionActive: false,
      })
      setCommandPending(false)
    }
    window.addEventListener('pagehide', endSessionOnPageExit)

    let readyAttempt = 0
    let readyTimer = 0
    const probeReady = () => {
      void fetchWithTimeout('/health/ready', {}, 10_000)
        .then((response) => {
          if (!response.ok) throw new Error('Voice services are not configured')
          // Warm the welcome so its TTS latency lands ahead of the click. Deliberately
          // not awaited: a greeting failure must never leave the app reporting that
          // voice services are unavailable, because Start works fine without it.
          void loadGreeting().catch(() => undefined)
          if (!mounted) return
          readyAttempt = 0
          setConnected(true)
          updateSnapshot({ ready: true, provider: 'Azure browser voice services', subtitle: '' })
        })
        .catch(() => {
          if (!mounted) return
          setConnected(false)
          readyAttempt += 1
          // Keep probing. This used to be a single shot, so one cold start or one
          // cellular stall left Start greyed out permanently, with nothing on
          // screen to say why and no way back except a manual reload.
          const delay = Math.min(30_000, 1_000 * 2 ** Math.min(readyAttempt, 5))
          updateSnapshot({
            subtitle: `Voice services are not reachable. Retrying in ${Math.round(delay / 1000)}s...`,
          })
          readyTimer = window.setTimeout(probeReady, delay)
        })
    }
    probeReady()

    return () => {
      mounted = false
      if (readyTimer) window.clearTimeout(readyTimer)
      window.removeEventListener('pagehide', endSessionOnPageExit)
      // Cancel any start still in flight so it cannot re-open the mic after teardown.
      runIdRef.current += 1
      activeRef.current = false
      stopLocalMedia()
      closeAudioOutput()
    }
  }, [closeAudioOutput, fetchWithTimeout, loadGreeting, stopLocalMedia, updateSnapshot])

  const sendCommand = useCallback(async (command: 'start' | 'stop') => {
    // Any newer tap supersedes this one. A start that is still awaiting the
    // network when Stop is pressed must abandon its work instead of finishing
    // it after teardown and leaving a stray mic, peer and muted audio context.
    const runId = runIdRef.current + 1
    runIdRef.current = runId
    const superseded = () => runIdRef.current !== runId
    setCommandPending(true)
    try {
      if (command === 'stop') {
        activeRef.current = false
        updateSnapshot({ state: 'stopping', detail: 'Ending the current session', inputLevel: 0 })
        stopLocalMedia()
        // Rotate the id first. The request below is not awaited, so a stop that
        // arrives late would otherwise delete the session that the next Start has
        // already created under the same id.
        const endingSessionId = sessionIdRef.current
        sessionIdRef.current = crypto.randomUUID()
        // Teardown is already complete locally, so do not hold the UI on the
        // network. On a flaky mobile connection awaiting this either froze the
        // buttons or surfaced a failure for a stop that actually succeeded.
        void fetch('/api/session/stop', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ sessionId: endingSessionId }),
          keepalive: true,
        }).catch(() => undefined)
        updateSnapshot({
          state: 'idle',
          detail: 'Select Start to begin a voice session',
          subtitle: '',
          inputLevel: 0,
          sessionActive: false,
        })
        return
      }

      // Keep this above the first await. This is the proven iOS fix: one Web Audio
      // context is unlocked by the Start gesture and reused for every later clip.
      ensureAudioContext()

      activeRef.current = true
      acceptingSpeechRef.current = false
      updateSnapshot({ state: 'starting', detail: 'Requesting microphone access' })
      // Cached at mount, so this normally resolves instantly and only re-fetches
      // when that warm-up failed.
      const greetingReady = loadGreeting().catch(() => null)
      const playGreeting = async () => {
        const greeting = await greetingReady
        if (greeting) await playAudio(greeting.audio, greeting.mimeType, greeting.subtitle, false)
      }
      const requestMicrophone = () =>
        navigator.mediaDevices.getUserMedia({
          audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
          video: false,
        })

      // Request capture immediately, but do not emit audible samples yet. The
      // already-unlocked Web Audio context remains valid on iOS; waiting here only
      // prevents microphone/WebRTC route changes from interrupting the welcome.
      const mediaRequest = requestMicrophone()
      mediaRequest.catch(() => undefined)
      const releaseMedia = () =>
        void mediaRequest
          .then((stream) => stream.getTracks().forEach((track) => track.stop()))
          .catch(() => undefined)

      let startResponse: Response
      try {
        startResponse = await fetchWithTimeout('/api/session/start', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ sessionId: sessionIdRef.current }),
        })
      } catch (error) {
        releaseMedia()
        throw error
      }
      if (!startResponse.ok) {
        releaseMedia()
        throw new Error(await responseError(startResponse))
      }
      const started = (await startResponse.json()) as { provider: string }
      if (superseded()) {
        releaseMedia()
        return
      }

      const media = await mediaRequest
      if (superseded()) {
        media.getTracks().forEach((track) => track.stop())
        return
      }
      mediaRef.current = media
      setMicrophoneEnabled(false)
      startLevelMeter(media)
      // Capture may have changed WebKit's category; re-assert the interactive
      // session before negotiating the final WebRTC route.
      prepareInteractiveAudioSession()
      const peer = new RTCPeerConnection()
      peerRef.current = peer
      peer.addTrack(media.getAudioTracks()[0], media)
      const channel = peer.createDataChannel('oai-events')
      dataChannelRef.current = channel

      // Nothing used to watch the connection, so a drop on a network handover
      // left the app sitting in 'Listening' forever, silently ignoring speech.
      let dropTimer = 0
      const loseSession = (detail: string) => {
        if (dropTimer) {
          window.clearTimeout(dropTimer)
          dropTimer = 0
        }
        // Only act while this run still owns the connection; our own teardown
        // closes these objects and would otherwise re-enter here.
        if (peerRef.current !== peer || !activeRef.current) return
        runIdRef.current += 1
        activeRef.current = false
        stopLocalMedia()
        const lostSessionId = sessionIdRef.current
        sessionIdRef.current = crypto.randomUUID()
        void fetch('/api/session/stop', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ sessionId: lostSessionId }),
          keepalive: true,
        }).catch(() => undefined)
        updateSnapshot({ state: 'error', detail, inputLevel: 0, sessionActive: false })
        setCommandPending(false)
      }
      const onTransportState = (transportState: string) => {
        if (transportState === 'failed' || transportState === 'closed') {
          loseSession('The voice connection dropped. Select Start to reconnect.')
        } else if (transportState === 'disconnected') {
          // A brief blip usually recovers on its own, so give it a grace period
          // rather than killing a session that is about to come back.
          if (!dropTimer) {
            dropTimer = window.setTimeout(
              () => loseSession('The voice connection was lost. Select Start to reconnect.'),
              8_000,
            )
          }
        } else if ((transportState === 'connected' || transportState === 'completed') && dropTimer) {
          window.clearTimeout(dropTimer)
          dropTimer = 0
        }
      }
      peer.onconnectionstatechange = () => onTransportState(peer.connectionState)
      // connectionState only shipped in Safari 15.4, where the assignment above is
      // an inert expando that never fires. iceConnectionState goes back to iOS 11,
      // so on those builds this is the only thing that notices a dropped call.
      peer.oniceconnectionstatechange = () => onTransportState(peer.iceConnectionState)
      channel.onclose = () => loseSession('The voice connection closed. Select Start to reconnect.')
      channel.onerror = () => loseSession('The voice connection failed. Select Start to reconnect.')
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
      const negotiation = await fetchWithTimeout('/api/realtime/session', {
        method: 'POST',
        headers: { 'Content-Type': 'application/sdp', 'X-Session-Id': sessionIdRef.current },
        body: offer.sdp,
      })
      if (!negotiation.ok) throw new Error(await responseError(negotiation))
      await peer.setRemoteDescription({ type: 'answer', sdp: await negotiation.text() })
      await waitForDataChannelOpen(channel)
      if (superseded()) return
      updateSnapshot({
        provider: started.provider,
        inputLevel: 0,
        sessionActive: true,
      })
      // The session is live, so release the controls now. Leaving commandPending
      // set across the await below disabled BOTH buttons for the whole welcome,
      // which made the cancellation path unreachable from the UI.
      setCommandPending(false)
      // WebRTC is now carrying the microphone and the physical route is final.
      // Prime it silently, then play the welcome exactly once without clipping.
      await primeAudioOutput()
      if (superseded()) return
      await playGreeting()
      if (superseded()) return
      finishListeningTurn()
    } catch (error) {
      if (superseded()) return
      activeRef.current = false
      stopLocalMedia()
      const failedSessionId = sessionIdRef.current
      sessionIdRef.current = crypto.randomUUID()
      void fetch('/api/session/stop', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sessionId: failedSessionId }),
        keepalive: true,
      }).catch(() => undefined)
      updateSnapshot({
        state: 'error',
        detail: error instanceof Error ? error.message : 'The cloud voice service is not responding',
        inputLevel: 0,
        sessionActive: false,
      })
    } finally {
      // Only the newest command owns the button state; a superseded start must
      // not re-enable the controls in the middle of the run that replaced it.
      if (!superseded()) setCommandPending(false)
    }
  }, [
    ensureAudioContext,
    fetchWithTimeout,
    finishListeningTurn,
    loadGreeting,
    playAudio,
    primeAudioOutput,
    processTranscript,
    setMicrophoneEnabled,
    startLevelMeter,
    stopLocalMedia,
    updateSnapshot,
  ])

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
        const barWidth = Math.max(1.5, spacing * 0.23)
        context.beginPath()
        // roundRect landed in Safari 16.4. On older WebKit the TypeError escaped
        // draw() before it rescheduled itself, freezing the strip on frame one.
        if (typeof context.roundRect === 'function') {
          context.roundRect(x, y, barWidth, barHeight, 3)
        } else {
          context.rect(x, y, barWidth, barHeight)
        }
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
        <div className="wake-burst" aria-hidden="true">
          <i />
          <i />
          <i />
          <b>!</b>
        </div>
        <div className="sleep-face" aria-hidden="true">
          <span className="sleep-eye sleep-eye-left" />
          <span className="sleep-eye sleep-eye-right" />
          <span className="sleep-mouth" />
        </div>
        <div className="orb-eyes">
          <span />
          <span />
        </div>
      </div>
      <div className="sleep-zs" aria-hidden="true">
        <span>z</span>
        <span>z</span>
        <span>Z</span>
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
          {snapshot.state !== 'idle' && snapshot.state !== 'starting' ? (
            <h1>{config.title}</h1>
          ) : null}
          {snapshot.state === 'error' && snapshot.detail ? (
            <p className="status-reason">{snapshot.detail}</p>
          ) : null}
          <p
            className={`live-subtitle${snapshot.state === 'speaking' ? ' live-subtitle-advancing' : ''}`}
            dir="auto"
            key={snapshot.state === 'speaking' ? snapshot.subtitle : snapshot.state}
          >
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
