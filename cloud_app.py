from __future__ import annotations

import base64
import json
import mimetypes
import os
import queue
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator
from urllib.error import URLError
from urllib.request import urlopen

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from app import (
    SessionMemory,
    Settings,
    SpeechService,
    VoiceDemoError,
    WebGroundedAssistant,
    _load_dotenv,
    normalize_product_names,
    response_locale_for_request,
    transcription_keywords,
    transcription_prompt,
)


PROJECT_ROOT = Path(__file__).resolve().parent
WEB_ROOT = PROJECT_ROOT / "dist"
SESSION_TTL_SECONDS = 60 * 60
MAX_TRANSCRIPT_CHARACTERS = 8_000
STREAM_SENTINEL = object()
SESSION_GREETING = (
    "Welcome! Ask me about Saudi Arabia or TurnB, and I'll help you explore "
    "how we can support you."
)


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise VoiceDemoError(f"{name} must be an integer.") from exc
    if value < minimum:
        raise VoiceDemoError(f"{name} must be at least {minimum}.")
    return value


def _ndjson(event: dict[str, Any]) -> bytes:
    return (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")


def _open_browser_when_ready(url: str, *, timeout_seconds: float = 60.0) -> None:
    """Open the local UI only after Uvicorn is actually accepting requests."""
    health_url = f"{url.rstrip('/')}/health/live"
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            with urlopen(health_url, timeout=1.0) as response:
                if response.status == 200:
                    webbrowser.open(url, new=1)
                    return
        except (OSError, URLError):
            pass
        time.sleep(0.25)
    print(f"Local browser launch timed out waiting for {health_url}", flush=True)


def realtime_session_configuration(settings: Settings) -> dict[str, Any]:
    transcription: dict[str, Any] = {
        "model": settings.azure_transcription_deployment,
        "languages": ["ar", "en", "ml"],
        "delay": settings.openai_transcription_delay,
    }
    transcription["prompt"] = transcription_prompt(settings.openai_transcription_prompt)
    transcription["keywords"] = list(
        transcription_keywords(settings.openai_transcription_keywords)
    )

    return {
        "type": "transcription",
        "audio": {
            "input": {
                "transcription": transcription,
                # The browser owns end-of-turn detection and sends explicit
                # input_audio_buffer.commit events after its silence timeout.
                # Disable server VAD so both sides cannot commit the same turn.
                "turn_detection": None,
            }
        },
    }


async def negotiate_realtime_sdp(settings: Settings, offer: bytes) -> bytes:
    """Mint an ephemeral credential and proxy SDP without exposing either key."""
    endpoint = settings.azure_transcription_endpoint.rstrip("/")
    secret_url = f"{endpoint}/openai/v1/realtime/client_secrets"
    calls_url = f"{endpoint}/openai/v1/realtime/calls"
    async with httpx.AsyncClient(timeout=30.0) as client:
        token_response = await client.post(
            secret_url,
            headers={"api-key": settings.azure_transcription_api_key},
            json={"session": realtime_session_configuration(settings)},
        )
        if token_response.status_code >= 400:
            detail = token_response.text.strip()[:1_000]
            print(
                f"Realtime ephemeral-token request failed ({token_response.status_code}): {detail}",
                flush=True,
            )
            raise VoiceDemoError("Realtime session authentication failed.")
        try:
            ephemeral_token = str(token_response.json().get("value", "")).strip()
        except (TypeError, ValueError) as exc:
            raise VoiceDemoError("Realtime service returned an invalid token response.") from exc
        if not ephemeral_token:
            raise VoiceDemoError("Realtime service returned an empty ephemeral token.")

        sdp_response = await client.post(
            calls_url,
            headers={
                "Authorization": f"Bearer {ephemeral_token}",
                "Content-Type": "application/sdp",
            },
            content=offer,
        )
        if sdp_response.status_code >= 400:
            detail = sdp_response.text.strip()[:1_000]
            print(
                f"Realtime SDP negotiation failed ({sdp_response.status_code}): {detail}",
                flush=True,
            )
            raise VoiceDemoError("Realtime session negotiation failed.")
        return sdp_response.content


@dataclass
class CloudSession:
    memory: SessionMemory = field(default_factory=SessionMemory)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    turn_lock: threading.Lock = field(default_factory=threading.Lock)
    active: bool = True
    realtime_negotiated: bool = False
    last_access: float = field(default_factory=time.monotonic)

    def touch(self) -> None:
        self.last_access = time.monotonic()


class CloudVoiceService:
    def __init__(
        self,
        settings: Settings,
        *,
        speech: SpeechService | None = None,
        assistant: WebGroundedAssistant | None = None,
        max_sessions: int = 25,
    ):
        if settings.transcription_provider != "azure_openai":
            raise VoiceDemoError(
                "The cloud browser requires TRANSCRIPTION_PROVIDER=azure_openai."
            )
        missing = settings.missing_values()
        for name, value in (
            ("AZURE_TRANSCRIPTION_API_KEY", settings.azure_transcription_api_key),
            ("AZURE_TRANSCRIPTION_ENDPOINT", settings.azure_transcription_endpoint),
            ("AZURE_TRANSCRIPTION_DEPLOYMENT", settings.azure_transcription_deployment),
        ):
            if not value:
                missing.append(name)
        if missing:
            raise VoiceDemoError("Missing configuration: " + ", ".join(missing))

        self.settings = settings
        self.speech = speech or SpeechService(settings)
        self.assistant = assistant or WebGroundedAssistant(settings)
        self.max_sessions = max_sessions
        self._sessions: dict[str, CloudSession] = {}
        self._lock = threading.RLock()
        self._greeting_audio: bytes | None = None
        self._greeting_lock = threading.Lock()

    @classmethod
    def from_environment(cls) -> "CloudVoiceService":
        _load_dotenv()
        return cls(
            Settings.from_environment(),
            max_sessions=_env_int("CLOUD_MAX_SESSIONS", 25),
        )

    @staticmethod
    def _validate_session_id(session_id: str) -> str:
        session_id = session_id.strip()
        if not session_id or len(session_id) > 128:
            raise VoiceDemoError("A valid browser session ID is required.")
        if not all(character.isalnum() or character in "-_" for character in session_id):
            raise VoiceDemoError("The browser session ID contains invalid characters.")
        return session_id

    def _remove_expired_locked(self) -> None:
        cutoff = time.monotonic() - SESSION_TTL_SECONDS
        expired = [
            session_id
            for session_id, session in self._sessions.items()
            if session.last_access < cutoff
        ]
        for session_id in expired:
            self._sessions[session_id].cancel_event.set()
            del self._sessions[session_id]

    def start_session(self, session_id: str) -> CloudSession:
        session_id = self._validate_session_id(session_id)
        with self._lock:
            self._remove_expired_locked()
            existing = self._sessions.get(session_id)
            if existing is not None:
                existing.cancel_event.set()
                existing.memory.clear()
            elif len(self._sessions) >= self.max_sessions:
                raise VoiceDemoError("The voice service is at its session limit. Try again shortly.")
            session = CloudSession()
            self._sessions[session_id] = session
            return session

    def get_session(self, session_id: str) -> CloudSession:
        session_id = self._validate_session_id(session_id)
        with self._lock:
            self._remove_expired_locked()
            session = self._sessions.get(session_id)
            if session is None or not session.active:
                raise VoiceDemoError("The browser session is not active.")
            session.touch()
            return session

    def mark_realtime_negotiated(self, session_id: str) -> None:
        session = self.get_session(session_id)
        with self._lock:
            if session.realtime_negotiated:
                raise VoiceDemoError("This browser session already has a realtime connection.")
            session.realtime_negotiated = True
            session.touch()

    def reset_realtime_negotiation(self, session_id: str) -> None:
        try:
            session = self.get_session(session_id)
        except VoiceDemoError:
            return
        with self._lock:
            session.realtime_negotiated = False

    def stop_session(self, session_id: str) -> None:
        session_id = self._validate_session_id(session_id)
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is not None:
            session.active = False
            session.cancel_event.set()
            session.memory.clear()

    def greeting_audio(self) -> dict[str, str]:
        """Create the short welcome without adding a synthetic turn to memory."""
        with self._greeting_lock:
            if self._greeting_audio is None:
                self._greeting_audio = self.speech.synthesize_mp3(SESSION_GREETING, "en-US")
            audio = self._greeting_audio
        return {
            "audio": base64.b64encode(audio).decode("ascii"),
            "mimeType": "audio/mpeg",
            "subtitle": SESSION_GREETING,
        }

    def stream_answer(self, session_id: str, transcript: str) -> Iterator[bytes]:
        session = self.get_session(session_id)
        transcript = normalize_product_names(" ".join(str(transcript).split()))
        if not transcript:
            raise VoiceDemoError("The transcript was empty.")
        if len(transcript) > MAX_TRANSCRIPT_CHARACTERS:
            raise VoiceDemoError("The transcript was too long.")
        if not session.turn_lock.acquire(blocking=False):
            raise VoiceDemoError("This session is already processing a response.")

        return self._stream_locked_answer(session_id, session, transcript)

    def _stream_locked_answer(
        self,
        session_id: str,
        session: CloudSession,
        transcript: str,
    ) -> Iterator[bytes]:
        """Run a validated turn and release its lock when streaming finishes."""

        session.cancel_event.clear()
        events: queue.Queue[dict[str, Any] | object] = queue.Queue()

        def emit(event_type: str, **payload: Any) -> None:
            if not session.cancel_event.is_set():
                events.put({"type": event_type, **payload})

        def run_turn() -> None:
            tts_chunks: queue.Queue[str | object] = queue.Queue()
            tts_error: list[BaseException] = []
            locale = response_locale_for_request(transcript, "en-US")

            def run_tts() -> None:
                try:
                    while True:
                        chunk = tts_chunks.get()
                        if chunk is STREAM_SENTINEL:
                            return
                        if session.cancel_event.is_set():
                            continue
                        audio = self.speech.synthesize_mp3(str(chunk), locale)
                        emit(
                            "audio",
                            audio=base64.b64encode(audio).decode("ascii"),
                            mimeType="audio/mpeg",
                            subtitle=str(chunk),
                        )
                except BaseException as exc:
                    tts_error.append(exc)
                    session.cancel_event.set()

            tts_worker = threading.Thread(
                target=run_tts,
                name=f"cloud-tts-{session_id[:12]}",
                daemon=True,
            )
            tts_worker.start()

            def observe_stream_event(event_type: str) -> None:
                if event_type == "company.routing.started":
                    emit("state", state="thinking", detail="Understanding the question")
                elif event_type == "company.search.started":
                    emit(
                        "state",
                        state="searching",
                        detail="Searching TurnB and ScanB knowledge",
                    )
                elif event_type == "company.search.completed":
                    emit("state", state="thinking", detail="Preparing the response")
                elif event_type in {
                    "response.web_search_call.in_progress",
                    "response.web_search_call.searching",
                }:
                    emit("state", state="searching", detail="Checking current information")
                elif event_type == "response.web_search_call.completed":
                    emit("state", state="thinking", detail="Preparing the response")

            try:
                emit(
                    "state",
                    state="thinking",
                    detail="Preparing a response",
                    subtitle=transcript,
                )
                reply = self.assistant.answer_stream(
                    transcript,
                    locale,
                    history=session.memory.turns,
                    on_spoken_chunk=lambda chunk: tts_chunks.put(chunk),
                    on_stream_event=observe_stream_event,
                    cancel_event=session.cancel_event,
                )
                tts_chunks.put(STREAM_SENTINEL)
                tts_worker.join()
                if tts_error:
                    raise tts_error[0]
                if session.cancel_event.is_set():
                    emit("cancelled")
                    return
                session.memory.add(
                    transcript,
                    reply.spoken_text,
                    route=getattr(reply, "route", "saudi"),
                    is_company_discovery_question=getattr(
                        reply,
                        "is_company_discovery_question",
                        False,
                    ),
                )
                session.touch()
                emit("complete")
            except BaseException as exc:
                tts_chunks.put(STREAM_SENTINEL)
                if tts_worker.is_alive():
                    tts_worker.join(timeout=2.0)
                if session.cancel_event.is_set() and not tts_error:
                    events.put({"type": "cancelled"})
                else:
                    events.put({"type": "error", "message": str(exc)})
            finally:
                session.turn_lock.release()
                events.put(STREAM_SENTINEL)

        threading.Thread(
            target=run_turn,
            name=f"cloud-answer-{session_id[:12]}",
            daemon=True,
        ).start()

        while True:
            event = events.get()
            if event is STREAM_SENTINEL:
                return
            yield _ndjson(event)


def _service(request: Request) -> CloudVoiceService:
    service = getattr(request.app.state, "voice_service", None)
    if service is None:
        error = getattr(request.app.state, "startup_error", "Voice service is not ready.")
        raise HTTPException(status_code=503, detail=error)
    return service


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.voice_service = None
    app.state.startup_error = ""
    try:
        app.state.voice_service = CloudVoiceService.from_environment()
    except BaseException as exc:
        app.state.startup_error = str(exc)
        print(f"Cloud voice startup error: {exc}", flush=True)
    yield


app = FastAPI(title="TurnB Voice Reply", lifespan=lifespan)


@app.middleware("http")
async def security_headers(request: Request, call_next: Any) -> Response:
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "same-origin"
    response.headers["Permissions-Policy"] = "microphone=(self)"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
        "script-src 'self'; connect-src 'self' https:; media-src 'self' blob:; "
        "object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
    )
    return response


@app.get("/health/live")
def health_live() -> dict[str, str]:
    return {"status": "live"}


@app.get("/health/ready")
def health_ready(request: Request) -> dict[str, str]:
    _service(request)
    return {"status": "ready"}


@app.post("/api/session/start")
async def start_session(request: Request) -> dict[str, Any]:
    payload = await request.json()
    session_id = str(payload.get("sessionId", ""))
    try:
        _service(request).start_session(session_id)
    except VoiceDemoError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "ok": True,
        "sessionId": session_id,
        "provider": "Azure OpenAI GPT Live Transcribe (browser WebRTC)",
    }


@app.post("/api/session/stop")
async def stop_session(request: Request) -> dict[str, bool]:
    payload = await request.json()
    try:
        _service(request).stop_session(str(payload.get("sessionId", "")))
    except VoiceDemoError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True}


@app.post("/api/session/greeting")
def session_greeting(request: Request) -> dict[str, str]:
    try:
        return _service(request).greeting_audio()
    except VoiceDemoError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/realtime/session")
async def create_realtime_session(request: Request) -> Response:
    service = _service(request)
    session_id = request.headers.get("x-session-id", "")
    content_type = request.headers.get("content-type", "")
    if not content_type.startswith("application/sdp"):
        raise HTTPException(status_code=415, detail="Expected application/sdp.")
    offer = await request.body()
    if not offer or len(offer) > 128_000:
        raise HTTPException(status_code=400, detail="Invalid SDP offer.")
    try:
        service.mark_realtime_negotiated(session_id)
    except VoiceDemoError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        answer = await negotiate_realtime_sdp(service.settings, offer)
    except httpx.HTTPError as exc:
        service.reset_realtime_negotiation(session_id)
        raise HTTPException(status_code=502, detail="Realtime service was unreachable.") from exc
    except VoiceDemoError as exc:
        service.reset_realtime_negotiation(session_id)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return Response(content=answer, media_type="application/sdp")


@app.post("/api/respond")
async def respond(request: Request) -> StreamingResponse:
    payload = await request.json()
    session_id = str(payload.get("sessionId", ""))
    transcript = str(payload.get("transcript", ""))
    try:
        stream = _service(request).stream_answer(session_id, transcript)
    except VoiceDemoError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return StreamingResponse(
        stream,
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/{path:path}")
def serve_frontend(path: str) -> Response:
    if not WEB_ROOT.is_dir():
        return JSONResponse(
            status_code=503,
            content={"error": "The frontend has not been built. Run npm run build."},
        )
    requested = path or "index.html"
    candidate = (WEB_ROOT / requested).resolve()
    try:
        candidate.relative_to(WEB_ROOT.resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="Forbidden")
    if not candidate.is_file():
        candidate = WEB_ROOT / "index.html"
    media_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
    return FileResponse(
        candidate,
        media_type=media_type,
        headers={
            "Cache-Control": (
                "no-cache" if candidate.name == "index.html" else "public, max-age=31536000, immutable"
            )
        },
    )


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "127.0.0.1")
    port = _env_int("PORT", 8000)
    if host in {"127.0.0.1", "localhost"}:
        local_url = f"http://127.0.0.1:{port}/"
        threading.Thread(
            target=_open_browser_when_ready,
            args=(local_url,),
            name="local-browser-launch",
            daemon=True,
        ).start()
    uvicorn.run("cloud_app:app", host=host, port=port, workers=1)
