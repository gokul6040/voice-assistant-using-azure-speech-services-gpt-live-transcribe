import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app import Settings, WebGroundedAssistant, company_language_instruction
from company_agent import (
    MAX_COMPANY_DISCOVERY_QUESTIONS,
    RETRIEVAL_MULTI,
    RETRIEVAL_SINGLE,
    ROUTE_COMPANY,
    ROUTE_SAUDI,
    AzureSearchCompanyRetriever,
    CompanyTurnPreparer,
    PreparedCompanyTurn,
    QuestionRouter,
    RouteDecision,
    SearchChunk,
    format_company_evidence,
    fuse_ranked_chunks,
)


def ns(**kwargs):
    return SimpleNamespace(**kwargs)


def cached_rules(call):
    return call["input"][0]["content"][0]["text"]


class FakeResponses:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return ns(output_text=self.outputs.pop(0), output=[])


class FakeClient:
    def __init__(self, outputs):
        self.responses = FakeResponses(outputs)


class FakeEmbeddings:
    def __init__(self, dimensions=3072):
        self.dimensions = dimensions
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return ns(data=[ns(embedding=[0.01] * self.dimensions)])


class FakeSearchClient:
    def __init__(self, results_by_query, *, delay=0.0):
        self.results_by_query = results_by_query
        self.delay = delay
        self.calls = []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        if self.delay:
            time.sleep(self.delay)
        return list(self.results_by_query.get(kwargs["search_text"], []))


class FakeCompanyPreparer:
    def __init__(self, prepared):
        self.prepared = prepared
        self.calls = []

    def prepare(self, transcript, history, **kwargs):
        self.calls.append((transcript, history, kwargs))
        for event in (
            "company.routing.started",
            f"company.routing.completed.{self.prepared.route}",
        ):
            if kwargs.get("on_event"):
                kwargs["on_event"](event)
        return self.prepared


class CompanyAgentTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(
            speech_key="speech-key",
            speech_endpoint="https://speech.example.test",
            speech_region="",
            azure_openai_api_key="openai-key",
            azure_openai_endpoint="https://example.openai.azure.com",
            azure_openai_deployment="gpt-5.4-mini",
        )

    def test_router_sends_your_company_to_turnb_rag(self):
        client = FakeClient(
            [
                """{
                    "route": "company",
                    "subject": "TurnB",
                    "standalone_query": "Overview of TurnB company",
                    "retrieval_mode": "single",
                    "needs_clarification": false,
                    "clarification_question": "",
                    "subqueries": []
                }"""
            ]
        )
        router = QuestionRouter(client, "gpt-5.6-luna")

        decision = router.route("Tell me about your company")

        self.assertEqual(decision.route, ROUTE_COMPANY)
        self.assertEqual(decision.subject, "TurnB")
        self.assertEqual(decision.retrieval_mode, RETRIEVAL_SINGLE)
        self.assertEqual(decision.standalone_query, "Overview of TurnB company")
        self.assertIn(
            "\"your company\" when they refer to your own offering",
            cached_rules(client.responses.calls[0]),
        )
        self.assertIn(
            "public event such as LEAP 2026",
            cached_rules(client.responses.calls[0]),
        )
        self.assertEqual(
            client.responses.calls[0]["prompt_cache_key"],
            "voice-router-rules-v5",
        )
        self.assertEqual(
            client.responses.calls[0]["prompt_cache_options"],
            {"mode": "explicit", "ttl": "30m"},
        )
        self.assertEqual(
            client.responses.calls[0]["input"][0]["content"][0][
                "prompt_cache_breakpoint"
            ],
            {"mode": "explicit"},
        )
        route_format = client.responses.calls[0]["text"]["format"]
        self.assertEqual(client.responses.calls[0]["model"], "gpt-5.6-luna")
        self.assertEqual(client.responses.calls[0]["reasoning"], {"effort": "none"})
        self.assertEqual(route_format["type"], "json_schema")
        self.assertTrue(route_format["strict"])

    def test_assistant_uses_dedicated_router_deployment(self):
        settings = Settings(
            speech_key="speech-key",
            speech_endpoint="https://speech.example.test",
            speech_region="",
            azure_openai_api_key="openai-key",
            azure_openai_endpoint="https://example.openai.azure.com",
            azure_openai_deployment="gpt-5.4-mini",
            azure_openai_router_deployment="gpt-5.6-luna",
            company_rag_enabled=True,
            azure_search_endpoint="https://search.example.test",
            azure_search_api_key="search-key",
        )

        answer_client = FakeClient([])
        router_client = FakeClient([])
        assistant = WebGroundedAssistant(
            settings,
            answer_client,
            router_client=router_client,
        )

        self.assertEqual(assistant.company_preparer.router.model, "gpt-5.6-luna")
        self.assertIs(assistant.company_preparer.router.client, router_client)
        self.assertIs(assistant.client, answer_client)
        self.assertEqual(settings.azure_openai_deployment, "gpt-5.4-mini")

    def test_assistant_builds_router_client_when_dedicated_key_is_added(self):
        settings = Settings(
            speech_key="speech-key",
            speech_endpoint="https://speech.example.test",
            speech_region="",
            azure_openai_api_key="answer-key",
            azure_openai_endpoint="https://answer.openai.azure.com",
            azure_openai_deployment="gpt-5.4-mini",
            azure_openai_router_api_key="router-key",
            azure_openai_router_endpoint="https://router.cognitiveservices.azure.com",
            azure_openai_router_deployment="gpt-5.6-luna",
            company_rag_enabled=True,
            azure_search_endpoint="https://search.example.test",
            azure_search_api_key="search-key",
        )
        answer_client = FakeClient([])
        router_client = FakeClient([])

        with patch(
            "openai.OpenAI",
            side_effect=[answer_client, router_client],
        ) as client_factory:
            assistant = WebGroundedAssistant(settings)

        self.assertIs(assistant.client, answer_client)
        self.assertIs(assistant.company_preparer.router.client, router_client)
        self.assertEqual(client_factory.call_count, 2)
        self.assertEqual(
            client_factory.call_args_list[1].kwargs,
            {
                "api_key": "router-key",
                "base_url": "https://router.cognitiveservices.azure.com/openai/v1/",
            },
        )

    def test_router_treats_unnamed_case_study_request_as_a_company_question(self):
        # Regression: "Do you have a case study about reducing margin erosion for a
        # retailer?" never says TurnB or ScanB, so the router previously sent it to
        # the Saudi path. The instructions must carry the semantic reasoning that
        # resolves it -- second-person address means TurnB, and a request for past
        # work is a portfolio question however the business problem is worded.
        # The live behaviour is covered by the case-study-margin-erosion golden query.
        question = "Do you have a case study about reducing margin erosion for a retailer?"
        client = FakeClient(
            [
                """{
                    "route": "company",
                    "subject": "TurnB case studies",
                    "standalone_query": "TurnB case study reducing retail margin erosion",
                    "retrieval_mode": "single",
                    "needs_clarification": false,
                    "clarification_question": "",
                    "subqueries": []
                }"""
            ]
        )
        router = QuestionRouter(client, "gpt-5.4-mini")

        decision = router.route(question)

        self.assertEqual(decision.route, ROUTE_COMPANY)
        instructions = cached_rules(client.responses.calls[0])
        self.assertIn("You speak as TurnB's own assistant", instructions)
        self.assertIn(
            "never by whether the words \"TurnB\" or \"ScanB\" appear", instructions
        )
        self.assertIn("case study", instructions)
        self.assertIn("margin erosion", instructions)
        self.assertIn("Data to Drive, AI to Scale, AI to Consult", instructions)
        self.assertIn("Phrase historical-evidence queries as \"TurnB case study\"", instructions)
        self.assertIn("one short subquery per problem", instructions)
        self.assertIn("ScanB impact plus supporting retail examples", instructions)
        self.assertIn(question, client.responses.calls[0]["input"][1]["content"])

    def test_router_uses_multi_query_for_advisory_company_question(self):
        client = FakeClient(
            [
                """{
                    "route": "company",
                    "subject": "ScanB",
                    "standalone_query": "How ScanB helps airport operators",
                    "retrieval_mode": "multi",
                    "needs_clarification": false,
                    "clarification_question": "",
                    "subqueries": [
                        "ScanB airport capabilities",
                        "ScanB airport integration requirements",
                        "ScanB airport case studies",
                        "ScanB deployment limitations",
                        "an extra query that must be removed"
                    ]
                }"""
            ]
        )
        router = QuestionRouter(client, "gpt-5.4-mini", max_subqueries=4)

        decision = router.route(
            "How can this help our airport company?",
            [ns(user_text="What is ScanB?", assistant_text="A product.", route="company")],
        )

        self.assertEqual(decision.route, ROUTE_COMPANY)
        self.assertEqual(decision.retrieval_mode, RETRIEVAL_MULTI)
        self.assertEqual(len(decision.subqueries), 4)
        self.assertIn(
            "Recent conversation", client.responses.calls[0]["input"][1]["content"]
        )
        self.assertIn("in concise English", cached_rules(client.responses.calls[0]))

    def test_router_discovery_is_adaptive_and_problem_first(self):
        client = FakeClient(
            [
                """{
                    "route": "company",
                    "subject": "TurnB retail inventory support",
                    "standalone_query": "TurnB retail stockout and aged inventory solutions",
                    "retrieval_mode": "multi",
                    "needs_clarification": false,
                    "clarification_question": "",
                    "subqueries": [
                        "TurnB stockout case study",
                        "TurnB aged inventory case study"
                    ]
                }"""
            ]
        )
        router = QuestionRouter(client, "gpt-5.6-luna")

        decision = router.route(
            "We run several retail stores and struggle with stockouts and aged stock."
        )

        self.assertFalse(decision.needs_clarification)
        rules = cached_rules(client.responses.calls[0])
        self.assertIn("adaptive, not as a fixed questionnaire", rules)
        self.assertIn("Ask zero questions", rules)
        self.assertIn("business problem or desired outcome matters most", rules)
        self.assertIn("company name is optional", rules)
        self.assertIn("stop immediately if there is enough context", rules)
        self.assertIn("job title", rules)
        self.assertIn("industry by itself is not enough", rules)
        self.assertIn("This rule is mandatory", rules)
        self.assertIn(
            "Adaptive company discovery questions already asked: 0 of 3",
            client.responses.calls[0]["input"][1]["content"],
        )

    def test_router_hard_stops_discovery_after_three_questions(self):
        client = FakeClient(
            [
                """{
                    "route": "company",
                    "subject": "TurnB business advisory",
                    "standalone_query": "TurnB business advisory based on available context",
                    "retrieval_mode": "single",
                    "needs_clarification": true,
                    "clarification_question": "What is your role?",
                    "subqueries": []
                }"""
            ]
        )
        history = [
            ns(
                user_text=f"Answer {index}",
                assistant_text=f"Discovery question {index}?",
                route="company",
                is_company_discovery_question=True,
            )
            for index in range(MAX_COMPANY_DISCOVERY_QUESTIONS)
        ]

        decision = QuestionRouter(client, "gpt-5.6-luna").route(
            "That is all I can share.",
            history,
        )

        self.assertFalse(decision.needs_clarification)
        self.assertEqual(decision.clarification_question, "")
        current_input = client.responses.calls[0]["input"][1]["content"]
        self.assertIn("3 of 3", current_input)
        self.assertIn("[adaptive discovery question]", current_input)

    def test_router_repairs_wrong_language_discovery_question(self):
        client = FakeClient(
            [
                """{
                    "route": "company",
                    "subject": "TurnB business advisory",
                    "standalone_query": "TurnB support for a distribution company",
                    "retrieval_mode": "single",
                    "needs_clarification": true,
                    "clarification_question": "ما التحدي الرئيسي الذي تريد تحسينه؟",
                    "subqueries": []
                }"""
            ]
        )

        decision = QuestionRouter(client, "gpt-5.6-luna").route(
            "I am a distribution director. How can TurnB help me?"
        )

        self.assertTrue(decision.needs_clarification)
        self.assertEqual(
            decision.clarification_question,
            "What is the main problem or priority you want to improve?",
        )
        self.assertIn(
            "Latest user language: English",
            client.responses.calls[0]["input"][1]["content"],
        )

    def test_router_keeps_saudi_as_the_non_company_path(self):
        client = FakeClient(
            [
                '{"route":"saudi","subject":"Riyadh","standalone_query":'
                '"Weather in Riyadh","retrieval_mode":"multi",'
                '"needs_clarification":true,"clarification_question":"Why?",'
                '"subqueries":["ignored"]}'
            ]
        )
        decision = QuestionRouter(client, "gpt-5.4-mini").route(
            "What is the weather in Riyadh?"
        )

        self.assertEqual(decision.route, ROUTE_SAUDI)
        self.assertEqual(decision.retrieval_mode, RETRIEVAL_SINGLE)
        self.assertFalse(decision.needs_clarification)
        self.assertEqual(decision.subqueries, ())

    def test_router_truncates_an_overlong_subject_without_rejecting_the_route(self):
        subject = "Saudi Vision 2030 fiscal and economic transformation " * 3
        client = FakeClient(
            [
                "{"
                '"route":"saudi",'
                f'"subject":"{subject}",'
                '"standalone_query":"Vision 2030 economic transformation",'
                '"retrieval_mode":"single",'
                '"needs_clarification":false,'
                '"clarification_question":"",'
                '"subqueries":[]'
                "}"
            ]
        )
        router = QuestionRouter(client, "gpt-5.6-luna")

        decision = router.route("How could Vision 2030 reshape the economy?")

        self.assertEqual(decision.route, ROUTE_SAUDI)
        self.assertEqual(decision.subject, subject.strip()[:100].rstrip())
        self.assertEqual(len(client.responses.calls), 1)
        self.assertIn(
            "subject to a concise noun phrase of at most 100 characters",
            cached_rules(client.responses.calls[0]),
        )

    def test_semantic_hybrid_retrieval_uses_large_embedding_k50_and_fetch20(self):
        results = {
            "ScanB airport capabilities": [
                {
                    "chunk_id": "chunk-1",
                    "document_id": "doc-1",
                    "title": "Approved ScanB overview",
                    "content": "Approved capability information.",
                    "product": "ScanB",
                    "industry": "Airports",
                    "use_case": "Operations",
                    "source_name": "Overview",
                    "source_path": "overview.md",
                    "@search.score": 0.04,
                    "@search.reranker_score": 3.7,
                }
            ]
        }
        search = FakeSearchClient(results)
        embeddings = FakeEmbeddings()
        retriever = AzureSearchCompanyRetriever(
            endpoint="https://turnb.search.windows.net",
            index_name="turnb-knowledge",
            api_key="query-key",
            embedding_client=ns(embeddings=embeddings),
            embedding_deployment="text-embedding-3-large",
            semantic_configuration="turnb-semantic",
            search_client=search,
        )
        decision = RouteDecision(
            route=ROUTE_COMPANY,
            subject="ScanB",
            standalone_query="ScanB airport capabilities",
            retrieval_mode=RETRIEVAL_SINGLE,
        )

        chunks = retriever.retrieve(decision)

        self.assertEqual([chunk.chunk_id for chunk in chunks], ["chunk-1"])
        self.assertEqual(embeddings.calls[0]["model"], "text-embedding-3-large")
        self.assertEqual(embeddings.calls[0]["dimensions"], 3072)
        call = search.calls[0]
        self.assertEqual(call["query_type"], "semantic")
        self.assertEqual(call["semantic_configuration_name"], "turnb-semantic")
        # Each subquery fetches a deeper pool than the final fused top_k of 10 so
        # RRF can still credit a chunk that narrowly misses one subquery's own
        # ranking -- see AzureSearchCompanyRetriever.search_fetch_k.
        self.assertEqual(call["top"], 20)
        self.assertEqual(
            call["filter"],
            "status eq 'published' and audience eq 'customer-facing'",
        )
        self.assertEqual(call["vector_filter_mode"], "preFilter")
        vector = call["vector_queries"][0]
        self.assertEqual(vector.k_nearest_neighbors, 50)
        self.assertEqual(vector.fields, "content_vector")

    def test_semantic_score_floor_drops_weak_company_evidence(self):
        search = FakeSearchClient(
            {
                "Unknown ScanB detail": [
                    {
                        "chunk_id": "weak",
                        "document_id": "doc",
                        "title": "Unrelated",
                        "content": "An unrelated company statement.",
                        "@search.reranker_score": 0.4,
                    }
                ]
            }
        )
        retriever = AzureSearchCompanyRetriever(
            endpoint="https://turnb.search.windows.net",
            index_name="turnb-knowledge",
            api_key="query-key",
            embedding_client=ns(embeddings=FakeEmbeddings()),
            embedding_deployment="text-embedding-3-large",
            semantic_configuration="turnb-semantic",
            min_semantic_score=1.0,
            search_client=search,
        )

        chunks = retriever.retrieve(
            RouteDecision(
                route=ROUTE_COMPANY,
                subject="ScanB",
                standalone_query="Unknown ScanB detail",
                retrieval_mode=RETRIEVAL_SINGLE,
            )
        )

        self.assertEqual(chunks, ())

    def test_multi_query_searches_execute_in_parallel_and_preserve_query_order(self):
        # Exclude the SDK's one-time module import from the concurrency timing.
        from azure.search.documents.models import VectorizedQuery  # noqa: F401

        queries = ["original", "capabilities", "integration"]
        search = FakeSearchClient(
            {
                query: [
                    {
                        "chunk_id": query,
                        "document_id": query,
                        "title": query,
                        "content": f"Evidence for {query}",
                    }
                ]
                for query in queries
            },
            delay=0.08,
        )
        retriever = AzureSearchCompanyRetriever(
            endpoint="https://turnb.search.windows.net",
            index_name="turnb-knowledge",
            api_key="query-key",
            embedding_client=ns(embeddings=FakeEmbeddings()),
            embedding_deployment="text-embedding-3-large",
            semantic_configuration="turnb-semantic",
            search_client=search,
        )
        decision = RouteDecision(
            route=ROUTE_COMPANY,
            subject="ScanB",
            standalone_query="original",
            retrieval_mode=RETRIEVAL_MULTI,
            subqueries=("capabilities", "integration"),
        )

        started = time.perf_counter()
        chunks = retriever.retrieve(decision)
        elapsed = time.perf_counter() - started

        self.assertLess(elapsed, 0.20)
        self.assertEqual(chunks[0].chunk_id, "original")
        self.assertEqual({call["search_text"] for call in search.calls}, set(queries))

    def test_fusion_deduplicates_content_and_prefers_document_diversity(self):
        doc_a = [
            SearchChunk(f"a-{index}", "doc-a", "A", f"Distinct A evidence {index}")
            for index in range(5)
        ]
        duplicate = SearchChunk("duplicate", "doc-c", "C", "Distinct A evidence 0")
        doc_b = SearchChunk("b-1", "doc-b", "B", "Distinct B evidence")

        fused = fuse_ranked_chunks(
            [doc_a, (duplicate, doc_b)],
            queries=["original", "subquery"],
            limit=6,
            max_chunks_per_document=2,
        )

        self.assertEqual(len(fused), 6)
        self.assertEqual(len({chunk.content for chunk in fused}), 6)
        self.assertIn("b-1", [chunk.chunk_id for chunk in fused[:3]])
        self.assertNotIn("duplicate", [chunk.chunk_id for chunk in fused])

    def test_fusion_keeps_strong_facet_evidence_over_repeated_generic_chunks(self):
        generic_chunks = [
            SearchChunk(
                f"generic-{index}",
                "overview",
                "Overview",
                f"Broad product overview {index}",
                semantic_score=1.8 - (index * 0.05),
            )
            for index in range(4)
        ]
        impact = SearchChunk(
            "impact",
            "product",
            "Impact",
            "Documented product impact figures.",
            semantic_score=2.7,
        )
        case_studies = [
            SearchChunk(
                f"case-{index}",
                f"case-doc-{index}",
                f"Case {index}",
                f"Specialist retail case study {index}",
                semantic_score=2.6 - (index * 0.05),
            )
            for index in range(3)
        ]

        fused = fuse_ranked_chunks(
            [
                [*generic_chunks, impact],
                [*generic_chunks, impact],
                [generic_chunks[0], *case_studies, *generic_chunks[1:]],
                [*generic_chunks, impact],
            ],
            queries=["original", "impact", "case studies", "interpretation"],
            limit=5,
            max_chunks_per_document=3,
        )

        selected_ids = {chunk.chunk_id for chunk in fused}
        self.assertEqual(
            selected_ids,
            {"impact", "case-0", "case-1", "case-2", "generic-0"},
        )
        self.assertGreater(fused[0].fused_score, fused[-1].fused_score)

    def test_evidence_format_is_bounded_and_closes_each_block(self):
        evidence = format_company_evidence(
            [SearchChunk("c1", "d1", "Title", "x" * 1000)],
            max_characters=300,
        )

        self.assertLessEqual(len(evidence), 300)
        self.assertTrue(evidence.endswith("</company_evidence>"))
        self.assertIn('"chunk_id": "c1"', evidence)

    def test_company_answer_has_no_web_tool_and_enforces_missing_information(self):
        prepared = PreparedCompanyTurn(
            decision=RouteDecision(
                route=ROUTE_COMPANY,
                subject="ScanB",
                standalone_query="Unsupported ScanB claim",
                retrieval_mode=RETRIEVAL_SINGLE,
            ),
            chunks=(
                SearchChunk(
                    "chunk-1",
                    "doc-1",
                    "Approved",
                    "ScanB has one approved capability.",
                ),
            ),
        )
        client = FakeClient(["Only the supported answer."])
        assistant = WebGroundedAssistant(
            self.settings,
            client=client,
            company_preparer=FakeCompanyPreparer(prepared),
        )

        reply = assistant.answer("Tell me an unsupported claim", "en-US")

        call = client.responses.calls[0]
        self.assertNotIn("tools", call)
        self.assertNotIn("tool_choice", call)
        self.assertEqual(call["reasoning"], {"effort": "low"})
        self.assertEqual(call["service_tier"], "priority")
        self.assertEqual(call["max_output_tokens"], 1600)
        self.assertEqual(call["prompt_cache_key"], "voice-company-en-US-rules-v6")
        self.assertEqual(
            call["prompt_cache_options"], {"mode": "explicit", "ttl": "30m"}
        )
        self.assertEqual(
            call["input"][0]["content"][0]["prompt_cache_breakpoint"],
            {"mode": "explicit"},
        )
        rules = cached_rules(call)
        self.assertIn("Never invent or estimate numbers", rules)
        self.assertIn("sales team for an accurate answer", rules)
        self.assertIn("do not have enough verified information", rules)
        self.assertIn("Never exceed 100 words", rules)
        self.assertIn("words for a simple", rules)
        self.assertIn("give a compact practical plan", rules)
        self.assertIn("no more than three relevant actions", rules)
        self.assertIn("Do not use headings, bullets, or numbered lists", rules)
        self.assertIn("SPOKEN INFORMATION-DENSITY GATE", rules)
        self.assertIn("give only a standard high-level", rules)
        self.assertIn("positioning statement", rules)
        self.assertIn("do not list service pillars", rules)
        self.assertIn("only when the user explicitly asks for that", rules)
        self.assertIn("category or when a specific item is essential", rules)
        self.assertIn("more than three plain-language areas first", rules)
        self.assertIn("ScanB has one approved capability", call["input"][1]["content"])
        self.assertEqual(reply.route, ROUTE_COMPANY)
        self.assertTrue(reply.company_rag_used)
        self.assertEqual(reply.retrieved_chunk_ids, ("chunk-1",))
        self.assertFalse(reply.web_search_used)

    def test_company_clarification_streams_without_search_or_answer_call(self):
        prepared = PreparedCompanyTurn(
            decision=RouteDecision(
                route=ROUTE_COMPANY,
                subject="ScanB",
                standalone_query="How ScanB helps the user's company",
                retrieval_mode=RETRIEVAL_MULTI,
                needs_clarification=True,
                clarification_question=(
                    "What kind of company do you operate, and which process are you "
                    "trying to improve?"
                ),
            )
        )
        client = FakeClient([])
        assistant = WebGroundedAssistant(
            self.settings,
            client=client,
            company_preparer=FakeCompanyPreparer(prepared),
        )
        deltas = []
        spoken = []
        events = []

        reply = assistant.answer_stream(
            "How can this help our company?",
            "en-US",
            on_text_delta=deltas.append,
            on_spoken_chunk=spoken.append,
            on_stream_event=events.append,
            cancel_event=threading.Event(),
        )

        self.assertEqual(client.responses.calls, [])
        self.assertEqual(deltas, [prepared.decision.clarification_question])
        self.assertEqual(spoken, [prepared.decision.clarification_question])
        self.assertEqual(reply.route, ROUTE_COMPANY)
        self.assertFalse(reply.company_rag_used)
        self.assertTrue(reply.is_company_discovery_question)
        self.assertEqual(events[0], "company.routing.started")

    def test_company_instruction_never_uses_empty_context_as_permission_to_guess(self):
        prepared = PreparedCompanyTurn(
            decision=RouteDecision(
                route=ROUTE_COMPANY,
                subject="TurnB",
                standalone_query="Unknown TurnB detail",
                retrieval_mode=RETRIEVAL_SINGLE,
            )
        )

        instruction = company_language_instruction("en-US", prepared)

        self.assertIn("No relevant approved TurnB evidence", instruction)
        self.assertIn("do not have enough verified information", instruction)
        self.assertIn("sales team for an accurate answer", instruction)
        self.assertIn("Do not fill the gap", " ".join(instruction.split()))
        self.assertIn("Never turn loosely related evidence", instruction)
        self.assertIn("do not answer the supported fragment", instruction)
        self.assertIn('Do not change "I" to "we"', instruction)

    def test_no_company_evidence_returns_deterministic_reply_without_answer_model(self):
        prepared = PreparedCompanyTurn(
            decision=RouteDecision(
                route=ROUTE_COMPANY,
                subject="ScanB",
                standalone_query="Unknown ScanB detail",
                retrieval_mode=RETRIEVAL_SINGLE,
            )
        )
        client = FakeClient([])
        assistant = WebGroundedAssistant(
            self.settings,
            client=client,
            company_preparer=FakeCompanyPreparer(prepared),
        )

        reply = assistant.answer("Tell me the unknown detail", "en-US")

        self.assertEqual(client.responses.calls, [])
        self.assertEqual(
            reply.spoken_text,
            "Sorry, I don't have enough verified information about that. Please "
            "speak with our sales team for an accurate answer.",
        )
        self.assertEqual(reply.route, ROUTE_COMPANY)
        self.assertFalse(reply.company_rag_used)
        self.assertFalse(reply.web_search_used)


if __name__ == "__main__":
    unittest.main()
