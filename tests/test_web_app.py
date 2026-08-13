import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from web_app import BrowserVoiceController


class BrowserVoiceControllerTests(unittest.TestCase):
    def test_voice_services_are_prepared_before_start_is_enabled(self):
        controller = BrowserVoiceController()
        recognition = SimpleNamespace(
            provider_name="Prepared GPT Live",
            prepare_calls=0,
        )

        def prepare():
            recognition.prepare_calls += 1

        recognition.prepare = prepare
        recognition.close = lambda: None
        settings = SimpleNamespace(missing_values=lambda: [])

        with (
            patch("web_app._load_dotenv"),
            patch("web_app.Settings.from_environment", return_value=settings),
            patch("web_app.SpeechService", return_value=object()),
            patch("web_app.WebGroundedAssistant", return_value=object()),
            patch("web_app.create_recognition_session", return_value=recognition),
        ):
            controller._prepare_services()

        snapshot = controller.snapshot()
        self.assertEqual(recognition.prepare_calls, 1)
        self.assertTrue(snapshot["ready"])
        self.assertEqual(snapshot["state"], "idle")
        self.assertEqual(snapshot["provider"], "Prepared GPT Live")

    def test_subscriber_receives_state_and_microphone_updates(self):
        controller = BrowserVoiceController()
        subscriber = controller.subscribe()

        initial = subscriber.get(timeout=0.1)
        self.assertEqual(initial["state"], "idle")
        self.assertFalse(initial["sessionActive"])
        self.assertFalse(initial["ready"])
        self.assertEqual(initial["subtitleText"], "")
        self.assertIsNone(initial["subtitleSpeaker"])

        controller.set_state("listening")
        listening = subscriber.get(timeout=0.1)
        self.assertEqual(listening["state"], "listening")

        controller.set_input_level(0.72)
        activity = subscriber.get(timeout=0.1)
        self.assertEqual(activity["inputLevel"], 0.72)

        controller.set_input_level(0.0)
        quiet = subscriber.get(timeout=0.1)
        self.assertEqual(quiet["inputLevel"], 0.0)

    def test_subtitles_include_speaker_and_spoken_language(self):
        controller = BrowserVoiceController()
        subscriber = controller.subscribe()
        subscriber.get(timeout=0.1)

        controller.set_subtitle("  مرحباً بك  ", speaker="assistant", locale="ar-SA")

        subtitle = subscriber.get(timeout=0.1)
        self.assertEqual(subtitle["subtitleText"], "مرحباً بك")
        self.assertEqual(subtitle["subtitleSpeaker"], "assistant")
        self.assertEqual(subtitle["subtitleLocale"], "ar-SA")

    def test_partial_transcript_is_visible_only_while_listening(self):
        controller = BrowserVoiceController()
        controller._snapshot.update(sessionActive=True, state="listening")

        controller.set_live_transcript("What is the weather", "en-US")

        snapshot = controller.snapshot()
        self.assertEqual(snapshot["subtitleText"], "What is the weather")
        self.assertEqual(snapshot["subtitleSpeaker"], "user")

        controller.set_state("thinking")
        controller.set_live_transcript("late partial", "en-US")
        self.assertEqual(controller.snapshot()["subtitleText"], "What is the weather")

    def test_browser_disconnect_can_stop_local_service_after_grace_period(self):
        controller = BrowserVoiceController()
        subscriber = controller.subscribe()
        subscriber.get(timeout=0.1)
        controller.unsubscribe(subscriber)

        self.assertTrue(controller.should_stop_without_browser(grace_seconds=0.0))

    def test_input_level_is_clamped_for_the_browser(self):
        controller = BrowserVoiceController()
        subscriber = controller.subscribe()
        subscriber.get(timeout=0.1)

        controller.set_input_level(4.0)
        snapshot = subscriber.get(timeout=0.1)
        self.assertEqual(snapshot["inputLevel"], 1.0)

    def test_session_does_not_start_until_services_are_prepared(self):
        controller = BrowserVoiceController()

        self.assertFalse(controller.start_session())
        self.assertFalse(controller.snapshot()["sessionActive"])

    def test_end_session_cancels_current_player_and_pauses_recognition(self):
        controller = BrowserVoiceController()
        pause_called = threading.Event()
        worker = Mock()
        worker.is_alive.return_value = True
        player = Mock()
        recognition = Mock()
        recognition.pause.side_effect = pause_called.set
        controller._worker = worker
        controller._active_player = player
        controller._recognition = recognition
        controller._snapshot["sessionActive"] = True

        self.assertTrue(controller.stop_session())

        player.cancel.assert_called_once_with()
        self.assertTrue(pause_called.wait(timeout=0.5))
        recognition.pause.assert_called_once_with()
        self.assertTrue(controller._stop_requested.is_set())
        self.assertEqual(controller.snapshot()["state"], "stopping")

    def test_end_session_returns_to_clean_start_ready_state(self):
        controller = BrowserVoiceController()
        worker = Mock()
        worker.is_alive.return_value = False
        controller._worker = worker
        controller._active_player = Mock()
        controller._stop_requested.set()
        controller._snapshot.update(
            ready=True,
            sessionActive=True,
            state="speaking",
            inputLevel=0.6,
            subtitleText="Old agent context",
            subtitleSpeaker="assistant",
            subtitleLocale="en-US",
        )

        self.assertTrue(controller.end_session())

        snapshot = controller.snapshot()
        self.assertEqual(snapshot["state"], "idle")
        self.assertTrue(snapshot["ready"])
        self.assertFalse(snapshot["sessionActive"])
        self.assertEqual(snapshot["inputLevel"], 0.0)
        self.assertEqual(snapshot["subtitleText"], "")
        self.assertIsNone(snapshot["subtitleSpeaker"])
        self.assertIsNone(snapshot["subtitleLocale"])
        self.assertTrue(controller._stop_requested.is_set())
        self.assertIsNone(controller._worker)

    def test_sessions_can_start_and_end_repeatedly(self):
        controller = BrowserVoiceController()
        recognition = Mock()
        recognition.provider_name = "Repeatable recognition"
        recognition.next_utterance.side_effect = lambda timeout=0.1: None
        controller._recognition = recognition
        controller._speech = object()
        controller._assistant = object()
        controller._snapshot["ready"] = True

        for _ in range(3):
            self.assertTrue(controller.start_session())
            self.assertTrue(controller.end_session(timeout=1.0))
            snapshot = controller.snapshot()
            self.assertEqual(snapshot["state"], "idle")
            self.assertFalse(snapshot["sessionActive"])
            self.assertTrue(snapshot["ready"])

        self.assertEqual(recognition.start.call_count, 3)
        self.assertGreaterEqual(recognition.pause.call_count, 3)


if __name__ == "__main__":
    unittest.main()
