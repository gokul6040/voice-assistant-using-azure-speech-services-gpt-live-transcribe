# Multilingual Saudi Voice Assistant

A Windows-friendly Python voice assistant for Arabic, English, and Malayalam. Press Enter once to begin a temporary continuous session, ask questions and follow-ups naturally, then press `Q` to end the session and erase its in-memory conversation history.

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
```

The GPT Live session is given the language hints `ar`, `en`, and `ml`, a Saudi-oriented transcription prompt, and low transcription delay. GPT Live Transcribe returns text rather than a detected-language field, so the application selects the answer and TTS locale from the dominant script in the transcript:

- `ar-SA` — Arabic, using `ar-SA-ZariyahNeural`
- `en-US` — English, using `en-US-AvaMultilingualNeural`
- `ml-IN` — Malayalam, using `ml-IN-SobhanaNeural`

## Requirements

You need:

1. An Azure OpenAI/Foundry resource with a `gpt-live-transcribe` deployment, key, and resource endpoint.
2. An Azure Speech resource and its key plus endpoint (or region), for TTS and STT fallback.
3. A separate or shared Azure OpenAI resource with a Responses-compatible answer-model deployment and web search enabled.
4. A working Windows microphone and speaker.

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


Optional transcription tuning:

```dotenv
OPENAI_TRANSCRIPTION_PROMPT=A voice assistant conversation in Saudi Arabia. Speakers may use Saudi Arabic, English, Malayalam, or switch between those languages.
OPENAI_TRANSCRIPTION_KEYWORDS=company name,product name,person name
LOCAL_VAD_RMS_THRESHOLD=450
LOCAL_VAD_SILENCE_MS=700
```

## Run

```powershell
.\.venv\Scripts\python.exe app.py
```

Press Enter once, wait for `Session started`, and speak. Pause naturally to submit the utterance. The terminal displays which transcription provider is active. The recognizer is paused while the assistant speaks, preventing it from hearing its own output, and resumes afterward without another key press.

The assistant answers directly in a natural conversational style. It does not append unsolicited offers or menus of possible follow-ups. If a question is incomplete, it asks one short clarification. Explicit requests such as “say that in English,” “in Arabic,” or “in Malayalam” switch both the answer language and the Azure TTS voice for that turn.

Press `Q` while listening to end the active session. During an answer, `Q` takes effect after playback. Ending a session clears all temporary conversation memory.
