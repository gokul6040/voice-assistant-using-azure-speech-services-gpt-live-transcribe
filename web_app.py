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


class BrowserVoiceController:
    """Own the continuous voice session and publish UI-safe state snapshots."""

    _RECOGNITION_CLEANUP_TIMEOUT_SECONDS = 2.5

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
        self._recognition_cleanup_lock = threading.Lock()
        self.shutdown_requested = threading.Event()
        self._ever_connected = False
        self._no_client_since: float | None = None
        self._browser_close_requested_at: float | None = None
        self._last_level_publish = 0.0
        self._snapshot: dict[str, Any] = {
            "state": "idle",
            "detail": STATE_DETAILS["idle"],
            "provider": "Voice services not started",
            "inputLevel": 0.0,
            "sessionActive": False,
            "ready": False,
            "subtitleText": "",
            "subtitleSpeaker": None,
            "subtitleLocale": None,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._snapshot)

    def _publish(self, **changes: Any) -> None:
        with self._lock:
            self._snapshot.update(changes)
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

    def set_subtitle(
        self,
        text: str = "",
        *,
        speaker: str | None = None,
        locale: str | None = None,
    ) -> None:
        """Publish the current turn as display-only text for the browser UI."""
        self._publish(
            subtitleText=text.strip(),
            subtitleSpeaker=speaker,
            subtitleLocale=locale,
        )

    def set_live_transcript(self, text: str, locale: str) -> None:
        with self._lock:
            is_listening = bool(
                self._snapshot.get("sessionActive")
                and self._snapshot.get("state") == "listening"
            )
        if is_listening:
            self.set_subtitle(text, speaker="user", locale=locale)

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
                on_transcript_delta=self.set_live_transcript,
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
            stop_requested = threading.Event()
            self._stop_requested = stop_requested
            self._snapshot["sessionActive"] = True
            self._worker = threading.Thread(
                target=self._voice_session_worker,
                args=(stop_requested,),
                name="browser-voice-session",
                daemon=True,
            )

        self.set_subtitle()
        self.set_state("listening")
        self._publish(sessionActive=True, inputLevel=0.0)
        self._worker.start()
        return True

    def stop_session(self) -> bool:
        with self._lock:
            worker = self._worker
            if worker is None or not worker.is_alive():
                return False
            player = self._active_player
            recognition = self._recognition
        self._stop_requested.set()
        # Never block the HTTP request thread on a speech SDK stop method.
        # A daemon interruption unblocks a session that is still entering its
        # provider start call; the worker later performs the bounded cleanup.
        self.set_input_level(0.0)
        self.set_state("stopping")
        if player is not None:
            player.cancel()
        if recognition is not None:
            threading.Thread(
                target=self._interrupt_recognition,
                args=(recognition,),
                name="voice-recognition-interrupt",
                daemon=True,
            ).start()
        return True

    def _interrupt_recognition(self, recognition: Any) -> None:
        with self._recognition_cleanup_lock:
            try:
                recognition.pause()
            except Exception:
                pass

    def end_session(self, *, timeout: float = 5.0) -> bool:
        """Stop the active worker and return only after its memory is cleared."""
        self.stop_session()
        with self._lock:
            worker = self._worker
            recognition = self._recognition

        if worker is not None and worker.is_alive():
            worker.join(timeout=max(0.0, timeout))

        worker_running = bool(worker is not None and worker.is_alive())
        with self._lock:
            ready = bool(self._snapshot.get("ready"))
            state = str(self._snapshot.get("state", "idle"))
            if self._worker is worker:
                self._worker = None
                self._active_player = None
            if worker_running and self._recognition is recognition:
                self._recognition = None
                ready = False

        changes: dict[str, Any] = {
            "sessionActive": False,
            "inputLevel": 0.0,
            "subtitleText": "",
            "subtitleSpeaker": None,
            "subtitleLocale": None,
        }
        if worker_running:
            changes.update(
                ready=False,
                state="starting",
                detail="Refreshing voice services",
            )
        elif ready:
            changes.update(state="idle", detail=STATE_DETAILS["idle"])
        elif state not in {"starting", "error"}:
            changes.update(state="idle", detail=STATE_DETAILS["idle"])
        self._publish(**changes)
        if worker_running and not self.shutdown_requested.is_set():
            self.prepare_async()
        return True

    def _cleanup_recognition(self, recognition: Any, *, close: bool) -> bool:
        """Run provider cleanup without allowing an SDK hang to trap the UI."""
        finished = threading.Event()

        def cleanup() -> None:
            with self._recognition_cleanup_lock:
                try:
                    if close:
                        recognition.close()
                    else:
                        recognition.pause()
                except Exception:
                    pass
                finally:
                    finished.set()

        threading.Thread(
            target=cleanup,
            name="voice-recognition-cleanup",
            daemon=True,
        ).start()
        return finished.wait(timeout=self._RECOGNITION_CLEANUP_TIMEOUT_SECONDS)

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

    def _voice_session_worker(self, stop_requested: threading.Event) -> None:
        memory = SessionMemory()
        fatal_error = False
        cleanup_completed = True
        with self._lock:
            speech = self._speech
            assistant = self._assistant
            recognition = self._recognition
        try:
            if speech is None or assistant is None or recognition is None:
                raise VoiceDemoError("Voice services are not ready.")
            self.set_state("listening")
            recognition.start()
            if stop_requested.is_set():
                return
            provider = recognition.provider_name
            self.set_provider(provider)
            self.set_state("listening")

            while not stop_requested.is_set():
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
                if stop_requested.is_set():
                    break
                self.set_input_level(0.0)
                self.set_subtitle(
                    utterance.transcript,
                    speaker="user",
                    locale=utterance.locale,
                )
                try:
                    self._answer_turn(
                        speech=speech,
                        assistant=assistant,
                        memory=memory,
                        utterance=utterance,
                        stop_requested=stop_requested,
                    )
                except VoiceDemoError as exc:
                    if not stop_requested.is_set():
                        self.set_state("error", str(exc))
                except Exception as exc:
                    if not stop_requested.is_set():
                        self.set_state("error", f"Unexpected error: {exc}")
                        if os.getenv("VOICE_DEMO_DEBUG", "").lower() in {
                            "1",
                            "true",
                            "yes",
                        }:
                            traceback.print_exc()

                if stop_requested.is_set():
                    break

                recognition.start()
                provider = recognition.provider_name
                self.set_provider(provider)
                self.set_subtitle()
                self.set_state("listening")

        except VoiceDemoError as exc:
            if not stop_requested.is_set():
                fatal_error = True
                self.set_state("error", str(exc))
        except Exception as exc:
            if not stop_requested.is_set():
                fatal_error = True
                self.set_state("error", f"Unexpected error: {exc}")
                if os.getenv("VOICE_DEMO_DEBUG", "").lower() in {
                    "1",
                    "true",
                    "yes",
                }:
                    traceback.print_exc()
        finally:
            if recognition is not None:
                cleanup_completed = self._cleanup_recognition(
                    recognition,
                    close=fatal_error,
                )
            memory.clear()
            self.set_input_level(0.0)
            with self._lock:
                is_current_worker = self._worker is threading.current_thread()
                if is_current_worker:
                    self._worker = None
                    self._active_player = None
                if (
                    is_current_worker
                    and not cleanup_completed
                    and self._recognition is recognition
                ):
                    self._recognition = None
            if not is_current_worker:
                return
            self._publish(sessionActive=False)
            if fatal_error or not cleanup_completed:
                with self._lock:
                    self._recognition = None
                self._publish(ready=False)
                if not self.shutdown_requested.is_set():
                    self.prepare_async()
            elif not self.shutdown_requested.is_set():
                self.set_subtitle()
                self.set_state("idle")

    def _answer_turn(
        self,
        *,
        speech: SpeechService,
        assistant: WebGroundedAssistant,
        memory: SessionMemory,
        utterance: Any,
        stop_requested: threading.Event,
    ) -> None:
        transcript = utterance.transcript
        locale = response_locale_for_request(transcript, utterance.locale)
        self.set_state("thinking")

        player = StreamingSpeechPlayer(speech, locale)
        with self._lock:
            self._active_player = player
        player.start()
        speaking_started = False
        spoken_chunks: list[str] = []

        def speak_chunk(chunk: str) -> None:
            nonlocal speaking_started
            if stop_requested.is_set():
                return
            spoken_chunks.append(chunk.strip())
            self.set_subtitle(
                " ".join(part for part in spoken_chunks if part),
                speaker="assistant",
                locale=locale,
            )
            if not speaking_started:
                speaking_started = True
                self.set_state("speaking")
            player.submit(chunk)

        def observe_stream_event(event_type: str) -> None:
            if stop_requested.is_set():
                return
            if event_type in {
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
                    cancel_event=stop_requested,
                )
            except BaseException:
                player.cancel()
                try:
                    player.wait()
                except VoiceDemoError:
                    pass
                if stop_requested.is_set():
                    return
                raise

            if stop_requested.is_set():
                player.cancel()
            else:
                player.close()
            player.wait()
            if not stop_requested.is_set():
                memory.add(transcript, reply.spoken_text)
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
            ended = self.server.controller.end_session()
            self._send_json(
                {"ok": ended, "ended": ended, **self.server.controller.snapshot()},
                HTTPStatus.OK if ended else HTTPStatus.SERVICE_UNAVAILABLE,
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
