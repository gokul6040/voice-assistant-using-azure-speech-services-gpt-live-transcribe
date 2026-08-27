from __future__ import annotations

import json
import mimetypes
import os
import queue
import socket
import sys
import threading
import time
import traceback
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from app import (
    SessionMemory,
    Settings,
    SpeechService,
    StreamingSpeechPlayer,
    VoiceDemoError,
    WebGroundedAssistant,
    _configure_console,
    _load_dotenv,
    create_recognition_session,
    is_passive_acknowledgement,
    response_locale_for_request,
)
from latency_metrics import LATENCY_LABELS, LatencyBaseline, elapsed_seconds


PROJECT_ROOT = Path(__file__).resolve().parent
WEB_ROOT = PROJECT_ROOT / "dist"

STATE_DETAILS = {
    "idle": "Select Start to begin a voice session",
    "starting": "Preparing the microphone and voice services",
    "listening": "Speak naturally",
    "thinking": "Preparing a response",
    "searching": "Checking current information",
    "speaking": "Playing the response",
    "stopping": "Ending the current session",
    "error": "The voice service could not complete the request",
}

SUBTITLE_MAX_CHARACTERS = 96


def compact_subtitle(text: str, *, max_characters: int = SUBTITLE_MAX_CHARACTERS) -> str:
    """Keep the newest spoken text visible without allowing it to dominate the UI."""
    text = " ".join(str(text).split())
    if len(text) <= max_characters:
        return text

    tail = text[-max_characters:]
    first_space = tail.find(" ")
    if 0 <= first_space < max_characters // 3:
        tail = tail[first_space + 1 :]
    return f"…{tail}"


class BrowserVoiceController:
    """Own the continuous voice session and publish UI-safe state snapshots."""

    def __init__(self):
        self._lock = threading.RLock()
        self._subscribers: set[queue.Queue[dict[str, Any]]] = set()
        self._worker: threading.Thread | None = None
        self._prepare_worker: threading.Thread | None = None
        self._speech: SpeechService | None = None
        self._assistant: WebGroundedAssistant | None = None
        self._recognition: Any = None
        self._active_player: StreamingSpeechPlayer | None = None
        self._stop_requested = threading.Event()
        self.shutdown_requested = threading.Event()
        self._ever_connected = False
        self._no_client_since: float | None = None
        self._browser_close_requested_at: float | None = None
        self._last_level_publish = 0.0
        self._subtitle_epoch = 0
        self._latency_baseline = LatencyBaseline()
        self._snapshot: dict[str, Any] = {
            "revision": 0,
            "state": "idle",
            "detail": STATE_DETAILS["idle"],
            "subtitle": "",
            "provider": "Voice services not started",
            "inputLevel": 0.0,
            "sessionActive": False,
            "ready": False,
            "latency": {},
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._snapshot)

    def _publish(self, **changes: Any) -> None:
        with self._lock:
            self._snapshot.update(changes)
            self._snapshot["revision"] = int(self._snapshot.get("revision", 0)) + 1
            snapshot = dict(self._snapshot)
            subscribers = tuple(self._subscribers)

        for subscriber in subscribers:
            try:
                subscriber.put_nowait(snapshot)
            except queue.Full:
                try:
                    subscriber.get_nowait()
                except queue.Empty:
                    pass
                try:
                    subscriber.put_nowait(snapshot)
                except queue.Full:
                    pass

    def set_state(self, state: str, detail: str | None = None) -> None:
        self._publish(
            state=state,
            detail=detail or STATE_DETAILS.get(state, ""),
        )

    def set_provider(self, provider: str) -> None:
        self._publish(provider=provider)

    def set_subtitle(self, text: str, *, epoch: int | None = None) -> None:
        with self._lock:
            if (
                not self._snapshot.get("sessionActive")
                or self._stop_requested.is_set()
                or (epoch is not None and epoch != self._subtitle_epoch)
            ):
                return
            self._publish(subtitle=compact_subtitle(text))

    def _subtitle_epoch_is_current(self, epoch: int) -> bool:
        with self._lock:
            return epoch == self._subtitle_epoch

    def set_input_level(self, level: float) -> None:
        level = max(0.0, min(1.0, float(level)))
        now = time.perf_counter()
        with self._lock:
            previous = float(self._snapshot.get("inputLevel", 0.0))
            if level > 0.0 and now - self._last_level_publish < 0.018:
                return
            if level == 0.0 and previous == 0.0:
                return
            self._last_level_publish = now
        self._publish(inputLevel=level)

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        subscriber: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=8)
        with self._lock:
            self._subscribers.add(subscriber)
            self._ever_connected = True
            self._no_client_since = None
            self._browser_close_requested_at = None
            snapshot = dict(self._snapshot)
        subscriber.put_nowait(snapshot)
        return subscriber

    def unsubscribe(self, subscriber: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers.discard(subscriber)
            if not self._subscribers:
                self._no_client_since = time.monotonic()

    def should_stop_without_browser(self, *, grace_seconds: float = 5.0) -> bool:
        with self._lock:
            disconnected = bool(
                self._ever_connected
                and not self._subscribers
                and self._no_client_since is not None
                and time.monotonic() - self._no_client_since >= grace_seconds
            )
            explicit_close = bool(
                self._browser_close_requested_at is not None
                and time.monotonic() - self._browser_close_requested_at >= 3.0
            )
            return disconnected or explicit_close

    def note_browser_closing(self) -> None:
        with self._lock:
            # A new EventSource subscription clears this signal, so a normal
            # page refresh has time to reconnect without stopping the service.
            if len(self._subscribers) <= 1:
                self._browser_close_requested_at = time.monotonic()

    def prepare_async(self) -> None:
        with self._lock:
            if self._snapshot.get("ready"):
                return
            if self._prepare_worker is not None and self._prepare_worker.is_alive():
                return
            self._prepare_worker = threading.Thread(
                target=self._prepare_services,
                name="browser-voice-prepare",
                daemon=True,
            )
        self.set_state("starting", "Preparing voice services")
        self._prepare_worker.start()

    def _prepare_services(self) -> None:
        recognition: Any = None
        try:
            _load_dotenv()
            settings = Settings.from_environment()
            missing = settings.missing_values()
            if missing:
                raise VoiceDemoError("Missing configuration: " + ", ".join(missing))

            speech = SpeechService(settings)
            assistant = WebGroundedAssistant(settings)
            recognition = create_recognition_session(
                settings,
                speech,
                on_input_level=self.set_input_level,
                on_transcript=self.set_subtitle,
                notify=lambda message: self._publish(detail=message.strip()),
            )
            prepare = getattr(recognition, "prepare", None)
            if callable(prepare):
                prepare()

            if self.shutdown_requested.is_set():
                recognition.close()
                return

            with self._lock:
                self._speech = speech
                self._assistant = assistant
                self._recognition = recognition
            self.set_provider(recognition.provider_name)
            self._publish(ready=True)
            self.set_state("idle")
        except VoiceDemoError as exc:
            if recognition is not None:
                try:
                    recognition.close()
                except Exception:
                    pass
            self._publish(ready=False)
            self.set_state("error", str(exc))
        except Exception as exc:
            if recognition is not None:
                try:
                    recognition.close()
                except Exception:
                    pass
            self._publish(ready=False)
            self.set_state("error", f"Unexpected error: {exc}")
            if os.getenv("VOICE_DEMO_DEBUG", "").lower() in {"1", "true", "yes"}:
                traceback.print_exc()

    def start_session(self) -> bool:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return False
            if not self._snapshot.get("ready") or self._recognition is None:
                return False
            self._stop_requested.clear()
            self._subtitle_epoch += 1
            self._snapshot["sessionActive"] = True
            self._snapshot["subtitle"] = ""
            self._worker = threading.Thread(
                target=self._voice_session_worker,
                name="browser-voice-session",
                daemon=True,
            )

        self.set_state("listening")
        self._publish(sessionActive=True, inputLevel=0.0)
        self._worker.start()
        return True

    def stop_session(self) -> bool:
        with self._lock:
            worker = self._worker
            if worker is None or not worker.is_alive():
                return False
            self._subtitle_epoch += 1
            player = self._active_player
            recognition = self._recognition
        self._stop_requested.set()
        # Publish feedback before touching SDK cleanup. Azure stop/pause calls
        # are best-effort and must never delay the visible button response.
        self.set_input_level(0.0)
        self._publish(subtitle="")
        self.set_state("stopping")
        if player is not None:
            player.cancel()
        if recognition is not None:
            try:
                recognition.pause()
            except Exception:
                pass
        return True

    def shutdown(self) -> None:
        self.shutdown_requested.set()
        self._stop_requested.set()
        self.set_input_level(0.0)
        with self._lock:
            recognition = self._recognition
            worker = self._worker
        if recognition is not None and (worker is None or not worker.is_alive()):
            try:
                recognition.close()
            except Exception:
                pass

    def _voice_session_worker(self) -> None:
        memory = SessionMemory()
        fatal_error = False
        with self._lock:
            speech = self._speech
            assistant = self._assistant
            recognition = self._recognition
        try:
            if speech is None or assistant is None or recognition is None:
                raise VoiceDemoError("Voice services are not ready.")
            self.set_state("listening")
            recognition.start()
            provider = recognition.provider_name
            self.set_provider(provider)
            self.set_state("listening")

            while not self._stop_requested.is_set():
                current_provider = recognition.provider_name
                if current_provider != provider:
                    provider = current_provider
                    self.set_provider(provider)

                utterance = recognition.next_utterance(timeout=0.1)
                if utterance is None:
                    continue
                if is_passive_acknowledgement(utterance.transcript):
                    continue

                recognition.pause()
                self.set_input_level(0.0)
                try:
                    self._answer_turn(
                        speech=speech,
                        assistant=assistant,
                        memory=memory,
                        utterance=utterance,
                    )
                except VoiceDemoError as exc:
                    if not self._stop_requested.is_set():
                        self.set_state("error", str(exc))
                except Exception as exc:
                    if not self._stop_requested.is_set():
                        self.set_state("error", f"Unexpected error: {exc}")
                        if os.getenv("VOICE_DEMO_DEBUG", "").lower() in {
                            "1",
                            "true",
                            "yes",
                        }:
                            traceback.print_exc()

                if self._stop_requested.is_set():
                    break

                recognition.start()
                provider = recognition.provider_name
                self.set_provider(provider)
                self.set_state("listening")

        except VoiceDemoError as exc:
            fatal_error = True
            self.set_state("error", str(exc))
        except Exception as exc:
            fatal_error = True
            self.set_state("error", f"Unexpected error: {exc}")
            if os.getenv("VOICE_DEMO_DEBUG", "").lower() in {"1", "true", "yes"}:
                traceback.print_exc()
        finally:
            if recognition is not None:
                try:
                    if fatal_error:
                        recognition.close()
                    else:
                        recognition.pause()
                except Exception:
                    pass
            memory.clear()
            self.set_input_level(0.0)
            self._publish(sessionActive=False, subtitle="")
            if fatal_error:
                with self._lock:
                    self._recognition = None
                self._publish(ready=False)
            elif not self.shutdown_requested.is_set():
                self.set_state("idle")

    def _answer_turn(
        self,
        *,
        speech: SpeechService,
        assistant: WebGroundedAssistant,
        memory: SessionMemory,
        utterance: Any,
    ) -> None:
        transcript = utterance.transcript
        locale = response_locale_for_request(transcript, utterance.locale)
        with self._lock:
            subtitle_epoch = self._subtitle_epoch
        self.set_subtitle(transcript, epoch=subtitle_epoch)
        self.set_state("thinking")

        speaking_started = False
        request_started_at = time.perf_counter()
        route_decided_at: float | None = None
        company_search_started_at: float | None = None
        company_search_completed_at: float | None = None
        first_model_text_at: float | None = None

        def start_spoken_chunk(_chunk: str) -> None:
            nonlocal speaking_started
            if (
                self._stop_requested.is_set()
                or not self._subtitle_epoch_is_current(subtitle_epoch)
            ):
                return
            if not speaking_started:
                speaking_started = True
                self.set_state("speaking")

        def show_spoken_progress(text: str) -> None:
            if not self._stop_requested.is_set():
                self.set_subtitle(text, epoch=subtitle_epoch)

        player = StreamingSpeechPlayer(
            speech,
            locale,
            on_chunk_started=start_spoken_chunk,
            on_chunk_progress=show_spoken_progress,
        )
        with self._lock:
            self._active_player = player
        player.start()

        def speak_chunk(chunk: str) -> None:
            if self._stop_requested.is_set():
                return
            player.submit(chunk)

        def observe_stream_event(event_type: str) -> None:
            nonlocal route_decided_at
            nonlocal company_search_started_at, company_search_completed_at
            nonlocal first_model_text_at
            if self._stop_requested.is_set():
                return
            now = time.perf_counter()
            if event_type == "company.routing.started":
                self.set_state("thinking", "Understanding the question")
            elif event_type.startswith("company.routing.completed."):
                route_decided_at = now
            elif event_type == "company.search.started":
                company_search_started_at = now
                self.set_state("searching", "Searching TurnB and ScanB knowledge")
            elif event_type == "company.search.completed":
                company_search_completed_at = now
                if not speaking_started:
                    self.set_state("thinking", "Knowledge found. Preparing the response")
            elif (
                event_type == "response.output_text.delta"
                and first_model_text_at is None
            ):
                first_model_text_at = now
            elif event_type in {
                "response.web_search_call.in_progress",
                "response.web_search_call.searching",
            }:
                self.set_state("searching")
            elif (
                event_type == "response.web_search_call.completed"
                and not speaking_started
            ):
                self.set_state("thinking", "Search complete. Preparing the response")

        try:
            try:
                reply = assistant.answer_stream(
                    transcript,
                    locale,
                    history=memory.turns,
                    on_spoken_chunk=speak_chunk,
                    on_stream_event=observe_stream_event,
                    cancel_event=self._stop_requested,
                )
            except BaseException:
                player.cancel()
                try:
                    player.wait()
                except VoiceDemoError:
                    pass
                if self._stop_requested.is_set():
                    return
                raise

            if self._stop_requested.is_set():
                player.cancel()
            else:
                player.close()
            player.wait()
            if not self._stop_requested.is_set():
                timing = getattr(utterance, "timing", None)
                transcript_received_at = getattr(
                    timing,
                    "transcript_received_at",
                    None,
                )
                speech_ended_at = getattr(timing, "speech_ended_at", None)
                measurements = {
                    "speech_end_to_transcript": elapsed_seconds(
                        speech_ended_at,
                        transcript_received_at,
                    ),
                    "transcript_to_route": elapsed_seconds(
                        transcript_received_at,
                        route_decided_at,
                    ),
                    "company_embedding_search": elapsed_seconds(
                        company_search_started_at,
                        company_search_completed_at,
                    ),
                    "request_to_first_model_text": elapsed_seconds(
                        request_started_at,
                        first_model_text_at,
                    ),
                    "first_model_text_to_tts_audio": elapsed_seconds(
                        first_model_text_at,
                        player.first_audio_at,
                    ),
                    "speech_end_to_first_audio": elapsed_seconds(
                        speech_ended_at,
                        player.first_audio_at,
                    ),
                }
                self._latency_baseline.record(measurements)
                summary = self._latency_baseline.summary()
                self._publish(
                    latency={
                        name: {
                            "label": LATENCY_LABELS[name],
                            "last": measurements.get(name),
                            **aggregate,
                        }
                        for name, aggregate in summary.items()
                    }
                )
                print(
                    self._latency_baseline.format_report(
                        measurements,
                        source="browser",
                    ),
                    flush=True,
                )
                memory.add(
                    transcript,
                    reply.spoken_text,
                    route=getattr(reply, "route", "saudi"),
                    is_company_discovery_question=getattr(
                        reply,
                        "is_company_discovery_question",
                        False,
                    ),
                )
        finally:
            with self._lock:
                if self._active_player is player:
                    self._active_player = None


class VoiceWebServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        controller: BrowserVoiceController,
    ):
        super().__init__(server_address, VoiceRequestHandler)
        self.controller = controller


class VoiceRequestHandler(BaseHTTPRequestHandler):
    server: VoiceWebServer
    protocol_version = "HTTP/1.1"

    def log_message(self, _format: str, *_args: Any) -> None:
        return

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/state":
            self._send_json(self.server.controller.snapshot())
            return
        if path == "/api/events":
            self._stream_events()
            return
        self._serve_static(path)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        content_length = int(self.headers.get("Content-Length", "0") or 0)
        if content_length:
            self.rfile.read(content_length)

        if path == "/api/session/start":
            started = self.server.controller.start_session()
            self._send_json(
                {"ok": True, "started": started, **self.server.controller.snapshot()}
            )
            return
        if path == "/api/session/stop":
            stopping = self.server.controller.stop_session()
            self._send_json(
                {"ok": True, "stopping": stopping, **self.server.controller.snapshot()}
            )
            return
        if path == "/api/client/closed":
            self.server.controller.note_browser_closing()
            self._send_json({"ok": True})
            return
        self._send_json({"ok": False, "error": "Not found"}, HTTPStatus.NOT_FOUND)

    def _stream_events(self) -> None:
        subscriber = self.server.controller.subscribe()
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        try:
            while not self.server.controller.shutdown_requested.is_set():
                try:
                    snapshot = subscriber.get(timeout=1.0)
                    # UI levels are ephemeral. If rendering briefly falls
                    # behind, send only the freshest reading rather than
                    # replaying an already-stale waveform backlog.
                    while True:
                        try:
                            snapshot = subscriber.get_nowait()
                        except queue.Empty:
                            break
                    payload = json.dumps(snapshot, ensure_ascii=False)
                    self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.server.controller.unsubscribe(subscriber)

    def _serve_static(self, request_path: str) -> None:
        if not WEB_ROOT.is_dir():
            self._send_json(
                {
                    "ok": False,
                    "error": "The frontend has not been built. Run npm run build.",
                },
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
            return

        relative = unquote(request_path).lstrip("/") or "index.html"
        candidate = (WEB_ROOT / relative).resolve()
        try:
            candidate.relative_to(WEB_ROOT.resolve())
        except ValueError:
            self.send_error(HTTPStatus.FORBIDDEN)
            return

        if not candidate.is_file():
            candidate = WEB_ROOT / "index.html"
        body = candidate.read_bytes()
        content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-cache" if candidate.name == "index.html" else "public, max-age=3600")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _stop_when_browser_closes(server: VoiceWebServer) -> None:
    while not server.controller.shutdown_requested.wait(timeout=1.0):
        if server.controller.should_stop_without_browser():
            server.controller.shutdown()
            server.shutdown()
            return


def run_web_app() -> None:
    _configure_console()
    if not WEB_ROOT.is_dir():
        raise VoiceDemoError(
            "The browser interface is not built. Run npm install and npm run build."
        )

    controller = BrowserVoiceController()
    controller.prepare_async()
    server = VoiceWebServer(("127.0.0.1", 0), controller)
    host, port = server.server_address
    url = f"http://{host}:{port}/"

    watchdog = threading.Thread(
        target=_stop_when_browser_closes,
        args=(server,),
        name="browser-close-watchdog",
        daemon=True,
    )
    watchdog.start()
    webbrowser.open(url, new=1)

    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        controller.shutdown()
        server.server_close()


if __name__ == "__main__":
    try:
        run_web_app()
    except VoiceDemoError as exc:
        if sys.stderr is not None:
            print(f"Browser interface error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
