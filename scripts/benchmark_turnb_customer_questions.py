"""Run 40 realistic new-customer questions through the live TurnB RAG assistant."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import ROUTE_COMPANY, Settings, WebGroundedAssistant  # noqa: E402


QUESTIONS = [
    "How is TurnB different from other analytics and AI consulting companies?",
    "Why should our company choose TurnB instead of a conventional analytics vendor?",
    "What does TurnB mean by White Box Clarity, and why should a customer care?",
    "What experience and delivery scale does TurnB have?",
    "Which industries has TurnB worked with?",
    "Can you explain TurnB's three main service pillars in simple terms?",
    "What kinds of business problems does Data to Drive solve?",
    "How can AI to Scale help an enterprise move from raw data to decisions?",
    "What does AI to Consult offer for improving enterprise efficiency?",
    "How does TurnB take a business problem from diagnosis through implementation?",
    "How can TurnB help us improve pricing and promotion decisions?",
    "What financial analytics and forecasting capabilities does TurnB provide?",
    "How could TurnB help us understand customers and reduce churn?",
    "What risk analytics and anomaly-detection services can TurnB provide?",
    "How can TurnB improve sales forecasting and sales performance?",
    "What HR and workforce analytics use cases does TurnB support?",
    "Can TurnB help optimize inventory and supply-chain operations?",
    "What kinds of custom AI solutions does TurnB build for businesses?",
    "What can TurnB's Vision AI do with existing camera infrastructure?",
    "How does TurnB protect customer data, and is it ISO certified?",
    "What exactly is ScanB, and who is it designed for?",
    "How is ScanB different from a normal Power BI dashboard?",
    "What can business users ask through ScanB's conversational AI?",
    "What are ScanB AI Insight Capsules, and how would executives use them?",
    "How do ScanB Smart KPI Notifications work?",
    "How does ScanB product scanning help people working on the shop floor?",
    "Which retail functions and departments can ScanB cover?",
    "What Microsoft technologies are used in ScanB's architecture?",
    "What identity, permissions, and security controls are documented for ScanB?",
    "Can ScanB work with our existing systems and Power BI investment?",
    "What is the process for seeing a ScanB demo and running a pilot?",
    "What impact figures does ScanB report, and should we treat them as guaranteed?",
    "Do you have evidence that TurnB has improved automated inventory reordering?",
    "Do you have a retail example involving aged-stock reduction?",
    "How has TurnB helped a retailer investigate margin erosion?",
    "Do you have an example of reducing e-commerce order cancellations?",
    "Has TurnB built AI-powered support solutions for a global partner network?",
    "Do you have an example of using multiple AI agents for partner onboarding?",
    "How has TurnB applied AI and analytics to real-estate portfolio management?",
    "We are a multi-location retailer facing stockouts, aged inventory, and slow reporting. How could TurnB and ScanB help us?",
]


def percentile(values: list[float], percentage: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentage
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--question-number",
        action="append",
        type=int,
        default=[],
        help="Rerun only this numbered question and merge it into an existing report.",
    )
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    settings = Settings.from_environment()
    missing = settings.missing_values()
    if not settings.company_rag_enabled:
        missing.append("COMPANY_RAG_ENABLED=1")
    if missing:
        print("Missing configuration: " + ", ".join(missing), file=sys.stderr)
        return 2

    output_dir = ROOT / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "turnb-rag-40-question-benchmark.json"
    markdown_path = output_dir / "turnb-rag-40-question-benchmark.md"
    selected_numbers = set(args.question_number)
    if selected_numbers and not selected_numbers <= set(range(1, len(QUESTIONS) + 1)):
        print("--question-number must be between 1 and 40.", file=sys.stderr)
        return 2

    existing_by_number: dict[int, dict[str, object]] = {}
    if selected_numbers and json_path.is_file():
        previous = json.loads(json_path.read_text(encoding="utf-8"))
        existing_by_number = {
            int(item["number"]): item for item in previous.get("results", [])
        }

    assistant = WebGroundedAssistant(settings)
    results_by_number = dict(existing_by_number)

    for index, question in enumerate(QUESTIONS, 1):
        if selected_numbers and index not in selected_numbers:
            continue
        started = time.perf_counter()
        try:
            reply = assistant.answer(question, "en-US")
            elapsed = time.perf_counter() - started
            result = {
                "number": index,
                "question": question,
                "answer": reply.display_text,
                "answer_word_count": len(reply.display_text.split()),
                "elapsed_seconds": round(elapsed, 3),
                "route": reply.route,
                "company_rag_used": reply.company_rag_used,
                "retrieved_chunk_count": len(reply.retrieved_chunk_ids),
                "error": "",
            }
            status = "OK" if reply.route == ROUTE_COMPANY and reply.company_rag_used else "CHECK"
            print(f"{index:02d}/40 {status} {elapsed:.3f}s {question}", flush=True)
        except Exception as exc:  # Keep the benchmark report complete.
            elapsed = time.perf_counter() - started
            result = {
                "number": index,
                "question": question,
                "answer": "",
                "answer_word_count": 0,
                "elapsed_seconds": round(elapsed, 3),
                "route": "",
                "company_rag_used": False,
                "retrieved_chunk_count": 0,
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(f"{index:02d}/40 ERROR {elapsed:.3f}s {question}: {exc}", flush=True)
        results_by_number[index] = result

    results = [results_by_number[index] for index in sorted(results_by_number)]
    generated_at = datetime.now(UTC).isoformat()
    payload = {
        "generated_at_utc": generated_at,
        "latency_definition": (
            "Elapsed wall-clock time from submitting an independent text question "
            "through routing, retrieval, and complete answer generation; excludes TTS."
        ),
        "results": results,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    successful = [item for item in results if not item["error"]]
    latencies = [float(item["elapsed_seconds"]) for item in successful]
    word_counts = [int(item.get("answer_word_count", 0)) for item in successful]
    grounded = [
        item
        for item in successful
        if item["route"] == ROUTE_COMPANY and item["company_rag_used"]
    ]
    lines = [
        "# TurnB RAG: 40 New-Customer Questions",
        "",
        f"Generated: {generated_at}",
        "",
        "Latency measures the full text pipeline: routing, Azure AI Search retrieval, "
        "and complete answer generation. It excludes speech synthesis and playback.",
        "",
        "## Summary",
        "",
        f"- Questions: {len(results)}",
        f"- Successful answers: {len(successful)}",
        f"- Grounded company answers: {len(grounded)}",
    ]
    if latencies:
        lines.extend(
            [
                f"- Average: {statistics.fmean(latencies):.3f} seconds",
                f"- Median (p50): {statistics.median(latencies):.3f} seconds",
                f"- p95: {percentile(latencies, 0.95):.3f} seconds",
                f"- Fastest: {min(latencies):.3f} seconds",
                f"- Slowest: {max(latencies):.3f} seconds",
            ]
        )
    if word_counts:
        lines.extend(
            [
                f"- Average answer length: {statistics.fmean(word_counts):.1f} words",
                f"- Median answer length: {statistics.median(word_counts):.1f} words",
                f"- Longest answer: {max(word_counts)} words",
                f"- Answers over 100 words: {sum(count > 100 for count in word_counts)}",
            ]
        )
    lines.extend(["", "## Results", ""])
    for item in results:
        lines.extend(
            [
                f"### {item['number']}. {item['question']}",
                "",
                f"**Time taken:** {float(item['elapsed_seconds']):.3f} seconds",
                f"**Answer length:** {int(item.get('answer_word_count', 0))} words",
                "",
            ]
        )
        if item["error"]:
            lines.extend([f"**Error:** {item['error']}", ""])
        else:
            lines.extend(["**Answer:**", "", str(item["answer"]).strip(), ""])
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    print(f"Wrote {markdown_path}")
    print(f"Wrote {json_path}")
    within_length_limit = all(count <= 100 for count in word_counts)
    return 0 if len(grounded) == len(results) and within_length_limit else 1


if __name__ == "__main__":
    raise SystemExit(main())
