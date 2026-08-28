import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from cloud_app import (
    CloudVoiceService,
    _open_browser_when_ready,
    negotiate_realtime_sdp,
    realtime_session_configuration,
)


def settings(**changes):
    values = {
        "transcription_provider": "azure_openai",
        "azure_transcription_api_key": "transcription-key",
        "azure_transcription_endpoint": "https://voice.cognitiveservices.azure.com",
        "azure_transcription_deployment": "gpt-live-transcribe",
        "openai_transcription_delay": "low",
        "openai_transcription_prompt": "Arabic, English, or Malayalam conversation.",
        "openai_transcription_keywords": ("TurnB", "ScanB"),
        "local_vad_silence_ms": 700,
        "missing_values": lambda: [],
    }
    values.update(changes)
    return SimpleNamespace(**values)


class FakeSpeech:
    def synthesize_mp3(self, text, locale):
        return f"mp3:{locale}:{text}".encode()


class FakeAssistant:
    def __init__(self):
        self.transcripts = []
        self.is_company_discovery_question = False

    def answer_stream(self, transcript, locale, **callbacks):
        self.transcripts.append(transcript)
        callbacks["on_stream_event"]("company.search.started")
        callbacks["on_spoken_chunk"]("First sentence.")
        callbacks["on_spoken_chunk"]("Second sentence.")
        return SimpleNamespace(
            spoken_text="First sentence. Second sentence.",
            route="company",
            is_company_discovery_question=self.is_company_discovery_question,
        )


class FakeResponse:
    def __init__(self, status_code, *, payload=None, content=b"", text=""):
        self.status_code = status_code
        self._payload = payload
        self.content = content
        self.text = text

    def json(self):
        return self._payload


class FakeAsyncClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def post(self, url, **kwargs):
        self.requests.append((url, kwargs))
        return next(self.responses)


class CloudVoiceServiceTests(unittest.TestCase):
    def make_service(self, *, max_sessions=25):
        return CloudVoiceService(
            settings(),
            speech=FakeSpeech(),
            assistant=FakeAssistant(),
            max_sessions=max_sessions,
        )

    def test_local_browser_opens_only_after_health_check_succeeds(self):
        response = MagicMock()
        response.__enter__.return_value.status = 200
        with (
            patch("cloud_app.urlopen", return_value=response) as open_url,
            patch("cloud_app.webbrowser.open") as open_browser,
        ):
            _open_browser_when_ready("http://127.0.0.1:8000/")

        open_url.assert_called_once_with(
            "http://127.0.0.1:8000/health/live", timeout=1.0
        )
        open_browser.assert_called_once_with("http://127.0.0.1:8000/", new=1)

    def test_realtime_session_uses_browser_commit_and_multilingual_live_transcription(self):
        configuration = realtime_session_configuration(settings())

        self.assertEqual(configuration["type"], "transcription")
        self.assertNotIn("model", configuration)
        audio_input = configuration["audio"]["input"]
        self.assertEqual(audio_input["transcription"]["languages"], ["ar", "en", "ml"])
        self.assertEqual(
            audio_input["transcription"]["keywords"],
            [
                "TurnB",
                "ScanB",
                "LEAP",
                "MBS",
                "Mohammed bin Salman",
                "Vision 2030",
            ],
        )
        self.assertIn(
            "TurnB and ScanB are brand names",
            audio_input["transcription"]["prompt"],
        )
        self.assertIsNone(audio_input["turn_detection"])

    def test_realtime_negotiation_mints_ephemeral_token_before_sdp(self):
        client = FakeAsyncClient(
            [
                FakeResponse(200, payload={"value": "ephemeral-secret"}),
                FakeResponse(201, content=b"sdp-answer"),
            ]
        )

        with patch("cloud_app.httpx.AsyncClient", return_value=client):
            answer = asyncio.run(negotiate_realtime_sdp(settings(), b"sdp-offer"))

        self.assertEqual(answer, b"sdp-answer")
        token_url, token_request = client.requests[0]
        self.assertTrue(token_url.endswith("/openai/v1/realtime/client_secrets"))
        self.assertEqual(token_request["headers"], {"api-key": "transcription-key"})
        self.assertNotIn("model", token_request["json"]["session"])
        calls_url, calls_request = client.requests[1]
        self.assertTrue(calls_url.endswith("/openai/v1/realtime/calls"))
        self.assertEqual(calls_request["headers"]["Authorization"], "Bearer ephemeral-secret")
        self.assertEqual(calls_request["content"], b"sdp-offer")

    def test_sessions_have_isolated_conversation_memory(self):
        service = self.make_service()
        first = service.start_session("first-session")
        second = service.start_session("second-session")
        first.memory.add("one", "answer one")

        self.assertEqual(len(first.memory.turns), 1)
        self.assertEqual(second.memory.turns, ())

    def test_greeting_audio_is_cached_without_adding_conversation_memory(self):
        service = self.make_service()
        service.start_session("browser-1")

        greeting = service.greeting_audio()
        repeated = service.greeting_audio()

        self.assertEqual(greeting["mimeType"], "audio/mpeg")
        self.assertIn("Saudi Arabia or TurnB", greeting["subtitle"])
        self.assertEqual(greeting, repeated)
        self.assertEqual(service.get_session("browser-1").memory.turns, ())

    def test_stream_returns_ordered_audio_and_commits_memory(self):
        service = self.make_service()
        service.start_session("browser-1")

        events = [json.loads(line) for line in service.stream_answer("browser-1", "Tell me about TurnB")]

        self.assertEqual(events[0]["type"], "state")
        self.assertTrue(any(event.get("state") == "searching" for event in events))
        audio_events = [event for event in events if event["type"] == "audio"]
        self.assertEqual(
            [event["subtitle"] for event in audio_events],
            ["First sentence.", "Second sentence."],
        )
        self.assertEqual(events[-1]["type"], "complete")
        turns = service.get_session("browser-1").memory.turns
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0].user_text, "Tell me about TurnB")

    def test_stream_preserves_discovery_marker_in_session_memory(self):
        service = self.make_service()
        service.assistant.is_company_discovery_question = True
        service.start_session("browser-1")

        list(service.stream_answer("browser-1", "How can TurnB help us?"))

        turn = service.get_session("browser-1").memory.turns[0]
        self.assertTrue(turn.is_company_discovery_question)
        self.assertEqual(turn.company_discovery_questions_asked, 1)

    def test_stream_normalizes_product_names_before_routing_and_memory(self):
        service = self.make_service()
        service.start_session("browser-1")

        events = [
            json.loads(line)
            for line in service.stream_answer("browser-1", "Tell me about turnbeeee")
        ]

        self.assertEqual(service.assistant.transcripts, ["Tell me about TurnB"])
        self.assertEqual(events[0]["subtitle"], "Tell me about TurnB")
        self.assertEqual(
            service.get_session("browser-1").memory.turns[0].user_text,
            "Tell me about TurnB",
        )

    def test_session_limit_and_stop_are_enforced(self):
        service = self.make_service(max_sessions=1)
        service.start_session("browser-1")
        with self.assertRaisesRegex(Exception, "session limit"):
            service.start_session("browser-2")

        service.stop_session("browser-1")
        with self.assertRaisesRegex(Exception, "not active"):
            service.get_session("browser-1")

    def test_invalid_response_is_rejected_before_streaming_starts(self):
        service = self.make_service()

        with self.assertRaisesRegex(Exception, "not active"):
            service.stream_answer("missing-session", "Hello")


if __name__ == "__main__":
    unittest.main()
