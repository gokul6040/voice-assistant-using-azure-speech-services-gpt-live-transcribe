import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app import SessionMemory
from web_app import BrowserVoiceController, compact_subtitle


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
        self.assertEqual(initial["subtitle"], "")
        self.assertEqual(initial["revision"], 0)

        controller.set_state("listening")
        listening = subscriber.get(timeout=0.1)
        self.assertEqual(listening["state"], "listening")
        self.assertGreater(listening["revision"], initial["revision"])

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

    def test_subtitle_preserves_unicode_and_keeps_a_compact_rolling_tail(self):
        controller = BrowserVoiceController()
        controller._snapshot["sessionActive"] = True

        controller.set_subtitle("\u0645\u0627 \u0647\u0648 \u0627\u0644\u0637\u0642\u0633 \u0641\u064a \u0627\u0644\u0631\u064a\u0627\u0636\u061f")

        self.assertEqual(
            controller.snapshot()["subtitle"],
            "\u0645\u0627 \u0647\u0648 \u0627\u0644\u0637\u0642\u0633 \u0641\u064a \u0627\u0644\u0631\u064a\u0627\u0636\u061f",
        )
        compact = compact_subtitle("word " * 100, max_characters=40)
        self.assertTrue(compact.startswith("…"))
        self.assertLessEqual(len(compact), 41)

    def test_stale_subtitle_epoch_cannot_repopulate_a_new_session(self):
        controller = BrowserVoiceController()
        controller._snapshot["sessionActive"] = True
        controller._subtitle_epoch = 2

        controller.set_subtitle("Current session", epoch=2)
        current_revision = controller.snapshot()["revision"]
        controller.set_subtitle("Previous answer", epoch=1)

        snapshot = controller.snapshot()
        self.assertEqual(snapshot["subtitle"], "Current session")
        self.assertEqual(snapshot["revision"], current_revision)

    def test_start_session_clears_previous_subtitle(self):
        controller = BrowserVoiceController()
        controller._snapshot.update(
            ready=True,
            subtitle="Previous answer",
        )
        controller._recognition = Mock()
        worker = Mock()

        with patch("web_app.threading.Thread", return_value=worker):
            self.assertTrue(controller.start_session())

        snapshot = controller.snapshot()
        self.assertEqual(snapshot["subtitle"], "")
        self.assertTrue(snapshot["sessionActive"])
        worker.start.assert_called_once_with()

    def test_answer_turn_advances_subtitle_with_spoken_chunks(self):
        controller = BrowserVoiceController()
        controller._snapshot["sessionActive"] = True
        player = Mock()
        assistant = Mock()

        def answer_stream(transcript, locale, **callbacks):
            self.assertEqual(transcript, "\u062d\u062f\u062b\u0646\u064a \u0639\u0646 \u0627\u0644\u0631\u064a\u0627\u0636")
            self.assertEqual(locale, "ar-SA")
            self.assertEqual(controller.snapshot()["subtitle"], transcript)
            callbacks["on_spoken_chunk"]("\u0627\u0644\u0631\u064a\u0627\u0636 \u0639\u0627\u0635\u0645\u0629 \u0627\u0644\u0645\u0645\u0644\u0643\u0629.")
            callbacks["on_spoken_chunk"]("\u0648\u0647\u064a \u0645\u062f\u064a\u0646\u0629 \u062d\u064a\u0648\u064a\u0629.")
            return SimpleNamespace(
                display_text="\u0627\u0644\u0631\u064a\u0627\u0636 \u0639\u0627\u0635\u0645\u0629 \u0627\u0644\u0645\u0645\u0644\u0643\u0629. \u0648\u0647\u064a \u0645\u062f\u064a\u0646\u0629 \u062d\u064a\u0648\u064a\u0629.",
                spoken_text="\u0627\u0644\u0631\u064a\u0627\u0636 \u0639\u0627\u0635\u0645\u0629 \u0627\u0644\u0645\u0645\u0644\u0643\u0629. \u0648\u0647\u064a \u0645\u062f\u064a\u0646\u0629 \u062d\u064a\u0648\u064a\u0629.",
            )

        assistant.answer_stream.side_effect = answer_stream
        utterance = SimpleNamespace(
            transcript="\u062d\u062f\u062b\u0646\u064a \u0639\u0646 \u0627\u0644\u0631\u064a\u0627\u0636",
            locale="ar-SA",
        )

        def create_player(_speech, _locale, **callbacks):
            player.submit.side_effect = lambda chunk: (
                callbacks["on_chunk_started"](chunk),
                callbacks["on_chunk_progress"](chunk),
            )
            return player

        with patch("web_app.StreamingSpeechPlayer", side_effect=create_player):
            controller._answer_turn(
                speech=object(),
                assistant=assistant,
                memory=SessionMemory(),
                utterance=utterance,
            )

        self.assertEqual(
            controller.snapshot()["subtitle"],
            "\u0648\u0647\u064a \u0645\u062f\u064a\u0646\u0629 \u062d\u064a\u0648\u064a\u0629.",
        )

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
