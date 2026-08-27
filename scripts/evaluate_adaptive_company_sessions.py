"""Run five live multi-turn sessions through adaptive TurnB discovery and RAG."""

from __future__ import annotations

import json
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import (  # noqa: E402
    ROUTE_COMPANY,
    SessionMemory,
    Settings,
    WebGroundedAssistant,
    detect_transcript_locale,
)


SCENARIOS = [
    {
        "name": "Consumer lending risk",
        "purpose": "Starts with role and industry but no problem; should ask one useful question.",
        "expected_first_discovery": True,
        "turns": [
            "Hi, I'm Priya, strategy lead at a consumer lending company. How can TurnB help us?",
            "Our main issue is slow credit-risk reviews and spotting suspicious applications.",
            "What would you suggest as a sensible first step?",
        ],
    },
    {
        "name": "Multi-location retail inventory",
        "purpose": "Provides enough context immediately; should retrieve without discovery.",
        "expected_first_discovery": False,
        "turns": [
            "Hi, I manage operations for a retailer with 25 stores. We face stockouts, aged inventory, and slow reporting. How can TurnB and ScanB help?",
            "Do you have any relevant delivered examples or evidence?",
            "Give me a small starting plan for a pilot.",
        ],
    },
    {
        "name": "Real-estate portfolio forecasting",
        "purpose": "Tests a well-specified analytical problem and contextual follow-ups.",
        "expected_first_discovery": False,
        "turns": [
            "Hi, I'm a portfolio manager at a real-estate company. We need better revenue forecasting and live occupancy visibility. How could TurnB help?",
            "Have you delivered anything similar before?",
            "What should the first phase focus on?",
        ],
    },
    {
        "name": "Distribution planning",
        "purpose": "Starts broadly and supplies the operating problem after discovery.",
        "expected_first_discovery": True,
        "turns": [
            "Hi, I'm the commercial director at a distribution company. How can TurnB help me?",
            "We rely on manual weekly reports and our demand forecasts are often inaccurate.",
            "Can you turn that into a short practical plan?",
        ],
    },
    {
        "name": "Global partner support",
        "purpose": "Tests AI workflow advice and evidence retrieval without unnecessary questions.",
        "expected_first_discovery": False,
        "turns": [
            "Hi, I lead partner operations at a technology company. Onboarding and supporting our global partner network is too manual. How can TurnB help?",
            "Have you built a similar AI-powered support solution?",
            "What is a realistic way to begin?",
        ],
    },
]


def main() -> int:
    load_dotenv(ROOT / ".env")
    settings = Settings.from_environment()
    missing = settings.missing_values()
    if not settings.company_rag_enabled:
        missing.append("COMPANY_RAG_ENABLED=1")
    if missing:
        print("Missing configuration: " + ", ".join(missing), file=sys.stderr)
        return 2

    assistant = WebGroundedAssistant(settings)
    results: list[dict[str, object]] = []

    for session_number, scenario in enumerate(SCENARIOS, 1):
        memory = SessionMemory()
        turns: list[dict[str, object]] = []
        print(f"\nSession {session_number}/5: {scenario['name']}", flush=True)

        for turn_number, user_text in enumerate(scenario["turns"], 1):
            started = time.perf_counter()
            try:
                reply = assistant.answer(user_text, "en-US", history=memory.turns)
                elapsed = time.perf_counter() - started
                discovery = bool(reply.is_company_discovery_question)
                turn = {
                    "turn": turn_number,
                    "user": user_text,
                    "assistant": reply.display_text,
                    "word_count": len(reply.display_text.split()),
                    "elapsed_seconds": round(elapsed, 3),
                    "route": reply.route,
                    "company_rag_used": reply.company_rag_used,
                    "retrieved_chunk_count": len(reply.retrieved_chunk_ids),
                    "discovery_question": discovery,
                    "error": "",
                }
                memory.add(
                    user_text,
                    reply.spoken_text,
                    route=reply.route,
                    is_company_discovery_question=discovery,
                )
                state = "DISCOVERY" if discovery else "ANSWER"
                print(
                    f"  Turn {turn_number}: {state} {elapsed:.3f}s "
                    f"rag={reply.company_rag_used} chunks={len(reply.retrieved_chunk_ids)}",
                    flush=True,
                )
            except Exception as exc:
                elapsed = time.perf_counter() - started
                turn = {
                    "turn": turn_number,
                    "user": user_text,
                    "assistant": "",
                    "word_count": 0,
                    "elapsed_seconds": round(elapsed, 3),
                    "route": "",
                    "company_rag_used": False,
                    "retrieved_chunk_count": 0,
                    "discovery_question": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                print(f"  Turn {turn_number}: ERROR {elapsed:.3f}s {exc}", flush=True)
            turns.append(turn)

        discovery_count = sum(bool(turn["discovery_question"]) for turn in turns)
        grounded_count = sum(bool(turn["company_rag_used"]) for turn in turns)
        errors = [str(turn["error"]) for turn in turns if turn["error"]]
        first_discovery_matches = (
            bool(turns[0]["discovery_question"])
            == bool(scenario["expected_first_discovery"])
        )
        checks = {
            "no_errors": not errors,
            "all_routes_company": all(turn["route"] == ROUTE_COMPANY for turn in turns),
            "discovery_within_maximum": discovery_count <= 3,
            "first_turn_discovery_as_expected": first_discovery_matches,
            "at_least_one_grounded_answer": grounded_count >= 1,
            "answers_within_voice_limit": all(
                bool(turn["discovery_question"])
                or bool(turn["error"])
                or int(turn["word_count"]) <= 100
                for turn in turns
            ),
            "response_languages_match": all(
                bool(turn["error"])
                or detect_transcript_locale(
                    str(turn["assistant"]),
                    default="en-US",
                )
                == detect_transcript_locale(str(turn["user"]), default="en-US")
                for turn in turns
            ),
        }
        results.append(
            {
                "session": session_number,
                "name": scenario["name"],
                "purpose": scenario["purpose"],
                "expected_first_discovery": scenario["expected_first_discovery"],
                "discovery_question_count": discovery_count,
                "grounded_answer_count": grounded_count,
                "checks": checks,
                "passed": all(checks.values()),
                "turns": turns,
            }
        )

    generated_at = datetime.now(UTC).isoformat()
    all_turns = [turn for session in results for turn in session["turns"]]
    successful_turns = [turn for turn in all_turns if not turn["error"]]
    latencies = [float(turn["elapsed_seconds"]) for turn in successful_turns]
    payload = {
        "generated_at_utc": generated_at,
        "sessions": results,
        "summary": {
            "sessions": len(results),
            "passed_sessions": sum(bool(result["passed"]) for result in results),
            "turns": len(all_turns),
            "successful_turns": len(successful_turns),
            "grounded_answers": sum(
                bool(turn["company_rag_used"]) for turn in successful_turns
            ),
            "discovery_questions": sum(
                bool(turn["discovery_question"]) for turn in successful_turns
            ),
            "average_latency_seconds": (
                round(statistics.fmean(latencies), 3) if latencies else None
            ),
            "median_latency_seconds": (
                round(statistics.median(latencies), 3) if latencies else None
            ),
        },
    }

    report_dir = ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "turnb-adaptive-5-session-evaluation.json"
    markdown_path = report_dir / "turnb-adaptive-5-session-evaluation.md"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary = payload["summary"]
    lines = [
        "# TurnB Adaptive Discovery: Five Live Sessions",
        "",
        f"Generated: {generated_at}",
        "",
        "These are live text-pipeline runs through routing, adaptive discovery, "
        "Azure AI Search retrieval, and answer generation. Speech synthesis is excluded.",
        "",
        "## Summary",
        "",
        f"- Sessions passed: {summary['passed_sessions']}/{summary['sessions']}",
        f"- Successful turns: {summary['successful_turns']}/{summary['turns']}",
        f"- Grounded answers: {summary['grounded_answers']}",
        f"- Discovery questions: {summary['discovery_questions']}",
        f"- Average latency: {summary['average_latency_seconds']} seconds",
        f"- Median latency: {summary['median_latency_seconds']} seconds",
        "",
    ]
    for session in results:
        lines.extend(
            [
                f"## Session {session['session']}: {session['name']}",
                "",
                f"**Purpose:** {session['purpose']}",
                "",
                f"**Automated result:** {'PASS' if session['passed'] else 'CHECK'}",
                "",
                f"**Discovery questions asked:** {session['discovery_question_count']}",
                "",
            ]
        )
        for turn in session["turns"]:
            response_type = "Discovery question" if turn["discovery_question"] else "Grounded answer"
            lines.extend(
                [
                    f"### Turn {turn['turn']}",
                    "",
                    f"**User:** {turn['user']}",
                    "",
                    f"**Assistant:** {turn['assistant'] or turn['error']}",
                    "",
                    f"**Result:** {response_type}; route={turn['route'] or 'error'}; "
                    f"RAG={'yes' if turn['company_rag_used'] else 'no'}; "
                    f"chunks={turn['retrieved_chunk_count']}; "
                    f"time={turn['elapsed_seconds']}s; words={turn['word_count']}",
                    "",
                ]
            )
        failed_checks = [name for name, passed in session["checks"].items() if not passed]
        lines.extend(
            [
                "**Checks:** "
                + ("all passed" if not failed_checks else "failed: " + ", ".join(failed_checks)),
                "",
            ]
        )
    markdown_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"\nMarkdown report: {markdown_path}")
    print(f"JSON report: {json_path}")
    return 0 if all(bool(result["passed"]) for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
