"""Run a small routing and retrieval quality gate against a curated golden set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import Settings, azure_openai_base_url  # noqa: E402
from company_agent import (  # noqa: E402
    ROUTE_COMPANY,
    AzureSearchCompanyRetriever,
    QuestionRouter,
)


def main() -> int:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--golden",
        type=Path,
        default=ROOT / "knowledge" / "golden_queries.json",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        default=[],
        help="Run only the named golden case; repeat to select multiple cases.",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if not args.golden.is_file():
        print(
            "Golden set not found. Copy knowledge/golden_queries.example.json to "
            "knowledge/golden_queries.json and replace the placeholders.",
            file=sys.stderr,
        )
        return 2
    raw = json.loads(args.golden.read_text(encoding="utf-8"))
    cases = raw.get("cases") if isinstance(raw, dict) else None
    if not isinstance(cases, list) or not cases:
        print("The golden set must contain a non-empty cases array.", file=sys.stderr)
        return 2
    if args.case_id:
        selected_ids = set(args.case_id)
        cases = [case for case in cases if str(case.get("id") or "") in selected_ids]
        if not cases:
            print("No golden cases matched --case-id.", file=sys.stderr)
            return 2

    settings = Settings.from_environment()
    missing = settings.missing_values()
    if not settings.company_rag_enabled:
        missing.append("COMPANY_RAG_ENABLED=1")
    if missing:
        print("Missing configuration: " + ", ".join(missing), file=sys.stderr)
        return 2

    from openai import OpenAI

    client = OpenAI(
        api_key=settings.azure_openai_api_key,
        base_url=azure_openai_base_url(settings.azure_openai_endpoint),
    )
    router = QuestionRouter(
        client,
        settings.azure_openai_deployment,
        max_subqueries=settings.company_max_subqueries,
    )
    retriever = AzureSearchCompanyRetriever(
        endpoint=settings.azure_search_endpoint,
        index_name=settings.azure_search_index,
        api_key=settings.azure_search_api_key,
        embedding_client=client,
        embedding_deployment=settings.azure_openai_embedding_deployment,
        semantic_configuration=settings.azure_search_semantic_configuration,
        content_field=settings.azure_search_content_field,
        vector_field=settings.azure_search_vector_field,
        vector_dimensions=settings.azure_search_vector_dimensions,
        vector_k=settings.azure_search_vector_k,
        top_k=settings.company_rag_top_k,
        min_semantic_score=settings.company_min_semantic_score,
        search_filter=settings.company_search_filter,
    )

    failures = 0
    for position, case in enumerate(cases, 1):
        case_id = str(case.get("id") or f"case-{position}")
        question = str(case.get("question") or "").strip()
        expected_route = str(case.get("expected_route") or "").strip()
        if not question or expected_route not in {"saudi", "company"}:
            print(f"FAIL {case_id}: invalid question or expected_route")
            failures += 1
            continue

        decision = router.route(question)
        if args.verbose:
            print(
                f"DEBUG {case_id}: mode={decision.retrieval_mode} "
                f"standalone={decision.standalone_query!r} "
                f"subqueries={list(decision.subqueries)!r}"
            )
        if decision.route != expected_route:
            print(
                f"FAIL {case_id}: route {decision.route!r}; expected {expected_route!r}"
            )
            failures += 1
            continue
        if expected_route != ROUTE_COMPANY:
            print(f"PASS {case_id}: route={decision.route}")
            continue

        expected_ids = {
            str(value).strip()
            for value in case.get("expected_section_ids", [])
            if str(value).strip()
        }
        if not expected_ids:
            print(f"FAIL {case_id}: company case has no expected_section_ids")
            failures += 1
            continue
        chunks = retriever.retrieve(decision)
        if args.verbose:
            for rank, chunk in enumerate(chunks, 1):
                print(
                    f"  {rank:02d} semantic={chunk.semantic_score!r} "
                    f"fused={chunk.fused_score!r} section={chunk.section_id} "
                    f"queries={list(chunk.supporting_queries)!r}"
                )
        retrieved_ids = {chunk.section_id for chunk in chunks}
        missing_ids = expected_ids - retrieved_ids
        if missing_ids:
            print(
                f"FAIL {case_id}: missing expected sections {sorted(missing_ids)}; "
                f"retrieved {sorted(retrieved_ids)}"
            )
            failures += 1
        else:
            print(f"PASS {case_id}: route=company recall@10=1.0")

    passed = len(cases) - failures
    print(f"\nQuality gate: {passed}/{len(cases)} cases passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
