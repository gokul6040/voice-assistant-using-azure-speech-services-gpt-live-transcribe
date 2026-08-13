# Multilingual Saudi Voice Assistant

A Windows-friendly Python voice assistant for Arabic, English, and Malayalam. Its local browser interface shows a live microphone-responsive wave while listening, distinct processing and web-search states, and an animated output wave while the assistant speaks. It intentionally does not display conversation transcripts. The original terminal interface remains available.

GPT Live Transcribe is the primary speech-to-text engine. The existing Azure Speech recognizer remains an automatic fallback, while Azure Speech still handles text-to-speech. The Azure-hosted language model streams answers and intelligently uses web search only when current information is relevant.

## Architecture

```text
Default microphone (24 kHz mono PCM)
  -> local speech gate (silence is not continuously uploaded)
  -> Azure OpenAI gpt-live-transcribe persistent WebSocket
       -> Azure Speech STT fallback if unavailable
  -> transcript-script language selection (Arabic / English / Malayalam)
  -> temporary in-memory conversation history
  -> Azure OpenAI Responses API + model-routed web_search
  -> streaming answer in the user's language
  -> Azure Speech text-to-speech
  -> default speaker
  -> automatically resume listening

Local browser UI
  <- live state and microphone-level events from Python
  -> Start / End session controls
  -> closing the browser stops the local application
```

The GPT Live session is given the language hints `ar`, `en`, and `ml`, a Saudi-oriented transcription prompt, and low transcription delay. The application selects the answer and TTS locale from the dominant script in the latest transcript. This transcript-based choice also corrects occasional mismatches in recognizer language metadata:

- `ar-SA` — Arabic, using `ar-SA-ZariyahNeural`
- `en-US` — English, using `en-US-SerenaMultilingualNeural` with the `friendly` speaking style
- `ml-IN` — Malayalam, using `ml-IN-SobhanaNeural`

## Requirements

You need:

1. An Azure OpenAI/Foundry resource with a `gpt-live-transcribe` deployment, key, and resource endpoint.
2. An Azure Speech resource and its key plus endpoint (or region), for TTS and STT fallback.
3. A separate or shared Azure OpenAI resource with a Responses-compatible answer-model deployment and web search enabled.
4. A working Windows microphone and speaker.
5. Node.js with npm, used to build the browser interface.

The GPT Live deployment can belong to a different Azure resource than the answer model, so the application keeps their endpoints and keys separate. Do not place keys in source code or commit `.env`.

## Install

Open PowerShell in this folder and run:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup.ps1
```

Or install manually:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npm install
npm run build
```

## Configure

Copy `.env.example` to `.env`, then fill in the credentials:

```dotenv
# Azure OpenAI GPT Live — primary STT
TRANSCRIPTION_PROVIDER=azure_openai
AZURE_TRANSCRIPTION_API_KEY=...
AZURE_TRANSCRIPTION_ENDPOINT=https://your-gpt-live-resource.cognitiveservices.azure.com
AZURE_TRANSCRIPTION_DEPLOYMENT=gpt-live-transcribe
OPENAI_TRANSCRIPTION_DELAY=low

# Azure Speech — TTS and automatic STT fallback
SPEECH_KEY=...
SPEECH_ENDPOINT=https://your-speech-resource.cognitiveservices.azure.com

# Azure-hosted LLM and intelligent web search
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://your-openai-resource.openai.azure.com
AZURE_OPENAI_DEPLOYMENT=gpt-5.4-mini

WEB_SEARCH_COUNTRY=SA
WEB_SEARCH_CITY=Riyadh
WEB_SEARCH_REGION=Riyadh
WEB_SEARCH_TIMEZONE=Asia/Riyadh
```

`SPEECH_REGION` can be used instead of `SPEECH_ENDPOINT`. Keep both Azure deployment settings equal to their actual deployment names.

If the Azure GPT Live configuration is missing or its connection fails, the program reports the issue and switches that session to Azure Speech STT. To deliberately use only Azure Speech, set `TRANSCRIPTION_PROVIDER=azure_speech`. A direct OpenAI alternative remains supported with `TRANSCRIPTION_PROVIDER=openai`, `OPENAI_API_KEY`, and `OPENAI_TRANSCRIPTION_MODEL`.

Optional transcription tuning:

```dotenv
OPENAI_TRANSCRIPTION_PROMPT=A voice assistant conversation in Saudi Arabia. Speakers may use Saudi Arabic, English, Malayalam, or switch between those languages.
OPENAI_TRANSCRIPTION_KEYWORDS=company name,product name,person name
LOCAL_VAD_RMS_THRESHOLD=450
VISUALIZER_RMS_THRESHOLD=180
LOCAL_VAD_SILENCE_MS=700
```

## Run

### Browser interface

Launch the interactive browser interface:

```powershell
.\start_gui.ps1
```

Select **Start** once and speak naturally. The session keeps listening after every answer until it is ended. The central visual indicates what the assistant is doing:

The compact subtitle beneath the state title shows the recognized speech in its original English, Arabic, or Malayalam script, then follows the assistant's actual TTS playback using word timing when available and sentence timing as a fallback. It keeps only a short rolling window on screen so longer answers do not crowd the interface.

- **Listening** — the green wave remains flat in silence and responds to real microphone activity.
- **Processing** — a blue animation shows that the response is being prepared.
- **Searching** — a violet animation appears when current information is being checked.
- **Speaking** — an amber waveform moves while Azure Speech plays the answer.

Select **End session** to immediately stop listening, cancel any response that is still being generated, stop active speech playback, and clear the temporary memory while leaving the interface open. The next Start begins a completely fresh session. Close the browser tab or window to exit the local application itself. A page refresh reconnects automatically.

### Terminal interface

```powershell
.\.venv\Scripts\python.exe app.py
```

Press Enter once, wait for `Session started`, and speak. Pause naturally to submit the utterance. The terminal displays which transcription provider is active. The recognizer is paused while the assistant speaks, preventing it from hearing its own output, and resumes afterward without another key press.

The assistant answers directly in a natural conversational style. Each reply follows the language of the latest utterance—English, Arabic, or Malayalam—regardless of languages used earlier in the conversation. It changes language only when that latest utterance explicitly asks, for example, “say that in English,” “in Arabic,” or “in Malayalam”; the answer language and Azure TTS voice switch together for that turn. It does not append unsolicited offers or menus of possible follow-ups. If a question is incomplete, it asks one short clarification.

Press `Q` while listening to end the active session. During an answer, `Q` takes effect after playback. Ending a session clears all temporary conversation memory.

## Test

All protocol construction, speech gating, transcript language selection, fallback behavior, response parsing, memory, streaming, and TTS queue tests run without cloud credentials:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
npm run build
```

## Behavior and limitations

- The assistant is Saudi-only. It answers requests with a genuine, meaningful connection to Saudi Arabia, including contextual follow-ups, Saudi comparisons, and the effect of wider topics on the Kingdom. It politely declines unrelated requests without searching for or answering their substance.
- Local speech gating waits for speech, includes short leading audio, and explicitly commits after a natural pause. It reduces unnecessary audio upload and avoids asking the transcription service to identify continuous room silence.
- GPT Live uses one persistent WebSocket for the voice session, avoiding a new network handshake for every question.
- If the GPT Live connection or microphone stream fails, the active session switches to Azure Speech STT and continues. Azure TTS is always used in this version.
- Language selection is deterministic from the returned script because GPT Live Transcribe does not provide detected-language metadata. For heavily code-switched text, the dominant Arabic, Latin, or Malayalam script selects one voice for the full answer.
- Web search uses `tool_choice="auto"`. The model searches current or changeable topics such as Saudi news, laws, weather, prices, schedules, and public officials; it skips greetings and ordinary memory-based follow-ups.
- Known non-fatal Pydantic serializer warnings caused by newer Azure web-search response objects are suppressed; other Python and SDK warnings remain visible.
- `search_context_size="low"`, low reasoning effort, streaming text, and sentence-by-sentence TTS remain enabled to reduce perceived latency.
- The most recent 20 successful turns are kept only in process memory. Ending the browser session, closing the browser, `Q` in terminal mode, or program exit clears them.
- Barge-in is not enabled: microphone capture is paused while the assistant speaks.

## Troubleshooting

- **GPT Live 401/403:** check `AZURE_TRANSCRIPTION_API_KEY` against the resource named by `AZURE_TRANSCRIPTION_ENDPOINT`; the key for another Azure OpenAI resource will not work.
- **GPT Live 404:** use the resource-level endpoint from Azure's Keys and Endpoint page and the exact `AZURE_TRANSCRIPTION_DEPLOYMENT` name. The application uses Azure's GA `/openai/v1/realtime?intent=transcription` route.
- **No microphone input:** allow desktop microphone access in Windows and confirm the intended microphone is the default device.
- **Too sensitive or not sensitive enough:** increase or decrease `LOCAL_VAD_RMS_THRESHOLD`. Adjust `LOCAL_VAD_SILENCE_MS` if turns commit too quickly or slowly.
- **Azure OpenAI 401/403:** recheck the Azure endpoint/key and confirm web search is enabled.
- **Deployment not found:** `AZURE_OPENAI_DEPLOYMENT` must be the deployment name, not only the underlying model name.
- **Detailed errors:** set `VOICE_DEMO_DEBUG=1`, rerun, and inspect the traceback without sharing credentials.

## References

- [OpenAI Realtime transcription](https://developers.openai.com/api/docs/guides/realtime-transcription)
- [OpenAI Realtime WebSocket](https://developers.openai.com/api/docs/guides/realtime-websocket)
- [Azure OpenAI Realtime WebSocket and transcription](https://learn.microsoft.com/azure/foundry/openai/how-to/realtime-audio-websockets)
- [Azure Responses API web search](https://learn.microsoft.com/azure/foundry/openai/how-to/web-search)
- [Azure Speech language and voice support](https://learn.microsoft.com/azure/ai-services/speech-service/language-support?tabs=stt-tts)
