from __future__ import annotations

import math
import threading
from collections import defaultdict
from numbers import Real
from typing import Mapping


LATENCY_LABELS = {
    "speech_end_to_transcript": "End of speech -> transcript",
    "transcript_to_route": "Transcript -> route decision",
    "company_embedding_search": "Company embedding and search",
    "request_to_first_model_text": "Request -> first model text",
    "first_model_text_to_tts_audio": "First model text -> first TTS audio",
    "speech_end_to_first_audio": "End of speech -> first audible response",
}


def elapsed_seconds(start: object, end: object) -> float | None:
    """Return a valid monotonic duration for optional timestamp-like values."""
    if (
        isinstance(start, bool)
        or isinstance(end, bool)
        or not isinstance(start, Real)
        or not isinstance(end, Real)
    ):
        return None
    duration = float(end) - float(start)
    if duration < 0 or not math.isfinite(duration):
        return None
    return duration


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


class LatencyBaseline:
    """Collect process-local latency samples and report rolling p50/p95 values."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._samples: dict[str, list[float]] = defaultdict(list)

    def record(self, measurements: Mapping[str, float | None]) -> None:
        with self._lock:
            for name in LATENCY_LABELS:
                value = measurements.get(name)
                if value is None or value < 0 or not math.isfinite(value):
                    continue
                self._samples[name].append(float(value))

    def summary(self) -> dict[str, dict[str, float | int]]:
        with self._lock:
            snapshot = {name: list(values) for name, values in self._samples.items()}
        return {
            name: {
                "count": len(values),
                "p50": _percentile(values, 0.50),
                "p95": _percentile(values, 0.95),
            }
            for name, values in snapshot.items()
            if values
        }

    def format_report(
        self,
        measurements: Mapping[str, float | None],
        *,
        source: str,
    ) -> str:
        summary = self.summary()
        lines = [f"\nLatency baseline ({source}):"]
        for name, label in LATENCY_LABELS.items():
            current = measurements.get(name)
            aggregate = summary.get(name)
            if current is None or aggregate is None:
                continue
            lines.append(
                f"  {label}: {current:.2f}s this turn | "
                f"p50 {aggregate['p50']:.2f}s | p95 {aggregate['p95']:.2f}s "
                f"(n={aggregate['count']})"
            )
        return "\n".join(lines)
