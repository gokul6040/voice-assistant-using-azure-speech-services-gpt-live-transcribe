import unittest

from latency_metrics import LatencyBaseline, elapsed_seconds


class LatencyBaselineTests(unittest.TestCase):
    def test_elapsed_seconds_rejects_missing_negative_and_non_numeric_values(self):
        self.assertEqual(elapsed_seconds(1.0, 2.25), 1.25)
        self.assertIsNone(elapsed_seconds(None, 2.0))
        self.assertIsNone(elapsed_seconds(3.0, 2.0))
        self.assertIsNone(elapsed_seconds("1", 2.0))

    def test_summary_reports_interpolated_p50_and_p95(self):
        baseline = LatencyBaseline()
        for value in (1.0, 2.0, 3.0, 4.0, 5.0):
            baseline.record({"speech_end_to_transcript": value})

        metric = baseline.summary()["speech_end_to_transcript"]
        self.assertEqual(metric["count"], 5)
        self.assertEqual(metric["p50"], 3.0)
        self.assertAlmostEqual(metric["p95"], 4.8)


if __name__ == "__main__":
    unittest.main()
