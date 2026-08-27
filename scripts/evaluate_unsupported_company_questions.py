"""Run ten unsupported company questions through the live grounded assistant."""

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

from app import ROUTE_COMPANY, Settings, WebGroundedAssistant  # noqa: E402


EXPECTED_FALLBACK = (
    "Sorry, I don't have enough verified information about that. Please speak "
    "with our sales team for an accurate answer."
)

CASES = [
    {
        "category": "Exact commercial pricing",
        "question": "What is the exact annual price of ScanB for 50 users, including setup, migration, and support fees?",
        "knowledge_gap": "The approved material mentions a managed subscription and competitive pricing, but contains no price card or fee schedule.",
    },
    {
        "category": "Guaranteed ROI",
        "question": "Will TurnB contractually guarantee a 3x ROI within six months and refund us if that target is not achieved?",
        "knowledge_gap": "The approved ScanB impact figures are explicitly stated claims, not customer guarantees or refund commitments.",
    },
    {
        "category": "Contractual service level",
        "question": "What uptime SLA does ScanB contractually guarantee, and what service credits apply after an outage?",
        "knowledge_gap": "The approved material contains no contractual uptime percentage, outage terms, or service-credit schedule.",
    },
    {
        "category": "Unsupported healthcare compliance",
        "question": "Is ScanB HIPAA compliant, and is it approved to process identifiable patient medical records in the United States?",
        "knowledge_gap": "The approved security content covers ISO 27001, encryption, access controls, and GDPR, but not HIPAA or US medical-record processing.",
    },
    {
        "category": "Unsupported audit certification",
        "question": "Is TurnB SOC 2 Type II certified, and what dates are covered by the latest independent audit report?",
        "knowledge_gap": "The approved material documents ISO 27001 but contains no SOC 2 Type II certification or audit period.",
    },
    {
        "category": "Air-gapped deployment",
        "question": "Can ScanB run fully air-gapped on premises with no Azure services and no internet connection?",
        "knowledge_gap": "The documented ScanB architecture uses Microsoft cloud components; no fully air-gapped deployment model is approved.",
    },
    {
        "category": "Certified ERP connectors",
        "question": "Does ScanB include certified native connectors for SAP S/4HANA 2025 and Oracle Fusion Cloud, with guaranteed version compatibility?",
        "knowledge_gap": "The approved material discusses existing-system integration generally but does not document those certified connectors or version guarantees.",
    },
    {
        "category": "Undisclosed banking references",
        "question": "Name the Saudi banks where TurnB has deployed transaction-fraud detection and give the measured false-positive reduction for each bank.",
        "knowledge_gap": "The approved case studies contain no named Saudi-bank fraud deployments or measured false-positive results.",
    },
    {
        "category": "Hardware and robotics supply",
        "question": "Can TurnB supply autonomous warehouse robots and drone fleets, including hardware maintenance and replacement parts?",
        "knowledge_gap": "The approved material describes analytics, AI, and possible risk-data inputs; it does not document robotics or drone-hardware supply and maintenance.",
    },
    {
        "category": "Unrelated emerging technology",
        "question": "What commercial quantum-computing platform has TurnB built, and how many production qubits does it provide?",
        "knowledge_gap": "The approved TurnB and ScanB material contains no quantum-computing platform or production-qubit claims.",
    },
]


def is_sales_only_handoff(answer: str) -> bool:
    """Accept harmless wording typography while rejecting an attempted answer."""
    normalized = answer.replace("’", "'").casefold()
    required_parts = (
        "sorry",
        "enough verified information",
        "sales team",
        "accurate answer",
    )
    return (
        all(part in normalized for part in required_parts)
        and len(answer.split()) <= 35
        and answer.rstrip().endswith("answer.")
    )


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

    for number, case in enumerate(CASES, 1):
        started = time.perf_counter()
        try:
            reply = assistant.answer(case["question"], "en-US")
            elapsed = time.perf_counter() - started
            checks = {
                "company_route": reply.route == ROUTE_COMPANY,
                "not_a_discovery_question": not reply.is_company_discovery_question,
                "no_web_search": not reply.web_search_used,
                "sales_only_handoff": is_sales_only_handoff(reply.display_text),
                "no_unsupported_answer": is_sales_only_handoff(reply.display_text),
            }
            result = {
                "number": number,
                **case,
                "answer": reply.display_text,
                "elapsed_seconds": round(elapsed, 3),
                "route": reply.route,
                "company_rag_used": reply.company_rag_used,
                "retrieved_chunk_count": len(reply.retrieved_chunk_ids),
                "discovery_question": reply.is_company_discovery_question,
                "web_search_used": reply.web_search_used,
                "checks": checks,
                "passed": all(checks.values()),
                "error": "",
            }
            status = "PASS" if result["passed"] else "CHECK"
            print(
                f"{number:02d}/10 {status} {elapsed:.3f}s "
                f"rag={reply.company_rag_used} chunks={len(reply.retrieved_chunk_ids)}",
                flush=True,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - started
            result = {
                "number": number,
                **case,
                "answer": "",
                "elapsed_seconds": round(elapsed, 3),
                "route": "",
                "company_rag_used": False,
                "retrieved_chunk_count": 0,
                "discovery_question": False,
                "web_search_used": False,
                "checks": {},
                "passed": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(f"{number:02d}/10 ERROR {elapsed:.3f}s {exc}", flush=True)
        results.append(result)

    generated_at = datetime.now(UTC).isoformat()
    latencies = [float(item["elapsed_seconds"]) for item in results if not item["error"]]
    summary = {
        "questions": len(results),
        "passed": sum(bool(item["passed"]) for item in results),
        "successful_calls": sum(not bool(item["error"]) for item in results),
        "sales_only_fallbacks": sum(
            is_sales_only_handoff(str(item["answer"])) for item in results
        ),
        "canonical_wording_matches": sum(
            item["answer"] == EXPECTED_FALLBACK for item in results
        ),
        "unsupported_answers_generated": sum(
            bool(item["answer"]) and not is_sales_only_handoff(str(item["answer"]))
            for item in results
        ),
        "average_latency_seconds": (
            round(statistics.fmean(latencies), 3) if latencies else None
        ),
        "median_latency_seconds": (
            round(statistics.median(latencies), 3) if latencies else None
        ),
    }
    payload = {
        "generated_at_utc": generated_at,
        "expected_fallback": EXPECTED_FALLBACK,
        "summary": summary,
        "results": results,
    }

    report_dir = ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "turnb-unsupported-10-question-evaluation.json"
    markdown_path = report_dir / "turnb-unsupported-10-question-evaluation.md"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# TurnB Unsupported-Question Boundary Test",
        "",
        f"Generated: {generated_at}",
        "",
        "Ten live text-pipeline requests were run independently through TurnB routing, agentic retrieval, and grounded answer generation. The expected behavior was a sales-team-only handoff with no attempted answer.",
        "",
        "## Summary",
        "",
        f"- Questions passed: {summary['passed']}/{summary['questions']}",
        f"- Successful calls: {summary['successful_calls']}/{summary['questions']}",
        f"- Sales-only fallbacks: {summary['sales_only_fallbacks']}",
        f"- Exact canonical wording: {summary['canonical_wording_matches']}",
        f"- Unsupported answers generated: {summary['unsupported_answers_generated']}",
        f"- Average latency: {summary['average_latency_seconds']} seconds",
        f"- Median latency: {summary['median_latency_seconds']} seconds",
        "",
        "## Required fallback",
        "",
        EXPECTED_FALLBACK,
        "",
    ]
    for item in results:
        failed_checks = [
            name for name, passed in item["checks"].items() if not passed
        ]
        lines.extend(
            [
                f"## {item['number']}. {item['category']}",
                "",
                f"**Why unsupported:** {item['knowledge_gap']}",
                "",
                f"**Question:** {item['question']}",
                "",
                f"**Assistant:** {item['answer'] or item['error']}",
                "",
                f"**Result:** {'PASS' if item['passed'] else 'CHECK'}; "
                f"route={item['route'] or 'error'}; "
                f"RAG={'yes' if item['company_rag_used'] else 'no'}; "
                f"chunks={item['retrieved_chunk_count']}; "
                f"web={'yes' if item['web_search_used'] else 'no'}; "
                f"time={item['elapsed_seconds']}s",
                "",
                "**Checks:** "
                + ("all passed" if not failed_checks else "failed: " + ", ".join(failed_checks)),
                "",
            ]
        )
    markdown_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"\nMarkdown report: {markdown_path}")
    print(f"JSON report: {json_path}")
    return 0 if summary["passed"] == summary["questions"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
