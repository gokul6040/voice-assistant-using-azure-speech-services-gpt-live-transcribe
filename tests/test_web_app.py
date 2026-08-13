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

        controller.set_state("listening")
        listening = subscriber.get(timeout=0.1)
        self.assertEqual(listening["state"], "listening")

        controller.set_input_level(0.72)
        activity = subscriber.get(timeout=0.1)
        self.assertEqual(activity["inputLevel"], 0.72)

        controller.set_input_level(0.0)
        quiet = subscriber.get(timeout=0.1)
        self.assertEqual(quiet["inputLevel"], 0.0)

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
        worker = Mock()
        worker.is_alive.return_value = True
        player = Mock()
        recognition = Mock()
        controller._worker = worker
        controller._active_player = player
        controller._recognition = recognition
        controller._snapshot["sessionActive"] = True

        self.assertTrue(controller.stop_session())

        player.cancel.assert_called_once_with()
        recognition.pause.assert_called_once_with()
        self.assertTrue(controller._stop_requested.is_set())
        self.assertEqual(controller.snapshot()["state"], "stopping")


if __name__ == "__main__":
    unittest.main()
