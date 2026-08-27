import json
import tempfile
import unittest
from pathlib import Path

from scripts.index_company_knowledge import (
    CHUNK_TOKEN_MAX,
    VECTOR_DIMENSIONS,
    ChunkUnit,
    ResolvedMetadata,
    SourceDocument,
    _process_parent,
    _resolve_metadata,
    _parse_heading_tree,
    _section_path_string,
    _split_oversized_unit,
    _validated_section_overrides,
    build_chunks,
    count_tokens,
    load_snapshot,
    write_snapshot,
)


ROOT = Path(__file__).resolve().parents[1]

_DEFAULT_METADATA = ResolvedMetadata(
    product="TurnB", industry="", use_case="", document_type="company-overview"
)


def _resolver(overrides_by_path, *, defaults=_DEFAULT_METADATA):
    def resolve(path):
        return _resolve_metadata(path, document_defaults=defaults, overrides_by_path=overrides_by_path)

    return resolve


def _units(markdown: str, overrides_by_path=None):
    root = _parse_heading_tree(markdown)
    resolve = _resolver(overrides_by_path or {})
    return _process_parent(root, resolve, document_id="doc")


def _write_document(directory: Path, name: str, text: str, **overrides) -> SourceDocument:
    path = directory / name
    path.write_text(text, encoding="utf-8")
    defaults = dict(
        path=path,
        source_path=name,
        document_id="doc",
        title="Doc",
        product="TurnB",
        industry="",
        use_case="",
        document_type="company-overview",
        tags=(),
        language="en",
        audience="customer-facing",
        status="published",
        version="v1",
        last_updated="2026-01-01T00:00:00+00:00",
        section_overrides=(),
    )
    defaults.update(overrides)
    return SourceDocument(**defaults)


class HeadingTreeChunkingTests(unittest.TestCase):
    def test_checked_in_index_matches_runtime_vector_and_semantic_settings(self):
        schema = json.loads(
            (ROOT / "infra" / "azure-search-index.json").read_text(encoding="utf-8")
        )
        fields = {field["name"]: field for field in schema["fields"]}

        self.assertEqual(schema["name"], "turnb-knowledge")
        self.assertEqual(fields["content_vector"]["dimensions"], VECTOR_DIMENSIONS)
        self.assertEqual(
            fields["content_vector"]["vectorSearchProfile"],
            "turnb-vector-profile",
        )
        self.assertEqual(
            schema["semantic"]["defaultConfiguration"], "turnb-semantic"
        )
        self.assertTrue(fields["status"]["filterable"])
        self.assertTrue(fields["audience"]["filterable"])
        for name in ("section_path", "section_id", "claim_type"):
            self.assertIn(name, fields)
            self.assertTrue(fields[name]["filterable"])
        semantic = schema["semantic"]["configurations"][0]["prioritizedFields"]
        keyword_fields = {
            item["fieldName"] for item in semantic["prioritizedKeywordsFields"]
        }
        self.assertTrue(
            {"product", "industry", "use_case", "tags"} <= keyword_fields
        )

    def test_snapshot_round_trip_validates_3072_dimension_vectors(self):
        chunk = {
            "chunk_id": "abc",
            "document_id": "doc",
            "content": "Approved content",
            "content_vector": [0.0] * VECTOR_DIMENSIONS,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.jsonl"
            write_snapshot(path, [chunk])

            loaded = load_snapshot(path)

        self.assertEqual(loaded, [chunk])

    def test_no_chunk_mixes_content_from_two_different_h1_sections(self):
        markdown = (
            "# Alpha\n\n## A1\n\nAlpha one text marker-alpha-1.\n\n"
            "## A2\n\nAlpha two text marker-alpha-2.\n\n"
            "# Beta\n\n## B1\n\nBeta one text marker-beta-1.\n"
        )

        units = _units(markdown)

        for unit in units:
            has_alpha = "marker-alpha" in unit.body
            has_beta = "marker-beta" in unit.body
            self.assertFalse(has_alpha and has_beta, unit.body)

    def test_case_study_children_stay_atomic_even_when_leaf_shaped(self):
        markdown = (
            "# Case Studies\n\n"
            "## Case A\n\n### Challenge\n\nChallenge text.\n\n### Approach\n\nApproach text.\n\n"
            "## Case B\n\nCase B leaf text.\n\n"
            "## Case C\n\nCase C leaf text.\n"
        )
        overrides = {("Case Studies",): {"document_type": "case-study"}}

        units = _units(markdown, overrides)

        self.assertEqual(len(units), 3)
        by_path = {unit.section_path_parts: unit for unit in units}
        self.assertIn(("Case Studies", "Case A"), by_path)
        self.assertIn(("Case Studies", "Case B"), by_path)
        self.assertIn(("Case Studies", "Case C"), by_path)
        self.assertNotIn("Case C leaf text", by_path[("Case Studies", "Case B")].body)
        self.assertNotIn("Case B leaf text", by_path[("Case Studies", "Case C")].body)

    def test_oversized_unit_is_split_under_the_token_ceiling(self):
        long_body = "\n\n".join(
            f"Paragraph {index} contains enough filler words to add real length here."
            for index in range(100)
        )
        unit = ChunkUnit(("Big",), "doc--big", long_body, _DEFAULT_METADATA)

        pieces = _split_oversized_unit(unit)

        self.assertGreater(len(pieces), 1)
        prefix_tokens = count_tokens(_section_path_string(("Big",)))
        for piece in pieces:
            self.assertLessEqual(count_tokens(piece.body) + prefix_tokens, CHUNK_TOKEN_MAX)

    def test_split_pieces_of_one_oversized_unit_share_one_section_id(self):
        long_body = " ".join(f"Sentence number {index} keeps going on." for index in range(220))
        unit = ChunkUnit(("Big",), "doc--big", long_body, _DEFAULT_METADATA)

        pieces = _split_oversized_unit(unit)

        self.assertGreater(len(pieces), 1)
        self.assertEqual({piece.section_id for piece in pieces}, {"doc--big"})

    def test_scanb_path_resolves_scanb_product_other_sections_keep_default(self):
        markdown = (
            "# ScanB\n\n## Feature One\n\nFeature one text.\n\n"
            "# Other\n\n## Detail\n\nOther detail text.\n"
        )
        overrides = {("ScanB",): {"product": "ScanB"}}

        units = _units(markdown, overrides)

        for unit in units:
            if unit.section_path_parts[0] == "ScanB":
                self.assertEqual(unit.metadata.product, "ScanB")
            else:
                self.assertEqual(unit.metadata.product, "TurnB")

    def test_nested_impact_figures_override_resolves_claim_type(self):
        markdown = (
            "# ScanB\n\n"
            "## Impact Figures\n\n"
            "### 2x Faster\n\nTwo x faster text.\n\n"
            "### 40 Percent Less\n\nForty percent text.\n\n"
            "## Other Feature\n\nOther feature text.\n"
        )
        overrides = {
            ("ScanB",): {"product": "ScanB"},
            ("ScanB", "Impact Figures"): {"claim_type": "impact-claim"},
        }

        units = _units(markdown, overrides)

        for unit in units:
            if unit.section_path_parts[:2] == ("ScanB", "Impact Figures"):
                self.assertEqual(unit.metadata.claim_type, "impact-claim")
            else:
                self.assertEqual(unit.metadata.claim_type, "")

    def test_every_chunk_has_a_non_empty_section_path(self):
        markdown = (
            "# ScanB\n\n## Feature One\n\nFeature one text.\n\n"
            "# Other\n\n## Detail\n\nOther detail text.\n"
        )

        units = _units(markdown)

        for unit in units:
            self.assertTrue(unit.section_path_parts)

    def test_leaf_siblings_isolated_by_default_merged_only_when_opted_in(self):
        no_merge_markdown = "# Business Analytics Services\n\n" + "\n\n".join(
            f"## Service {index}\n\nShort text {index}." for index in range(1, 6)
        )
        merge_markdown = "# Milestones\n\n" + "\n\n".join(
            f"## {2010 + index}\n\n- Event {index}." for index in range(5)
        )

        isolated_units = _units(no_merge_markdown)
        self.assertEqual(len(isolated_units), 5)

        merged_units = _units(
            merge_markdown, {("Milestones",): {"merge_siblings": True}}
        )
        self.assertLess(len(merged_units), 5)

    def test_merged_parent_folds_its_lead_in_into_the_merged_chunk(self):
        # Regression: a bare lead-in such as "the materials list the following
        # figures:" used to become its own chunk. It then out-ranked the chunks
        # holding the actual figures while carrying none of them itself.
        markdown = (
            "# Impact Figures\n\n"
            "The materials list the following impact figures:\n\n"
            "## 2x Faster\n\nTwo x faster detail.\n\n"
            "## 40 Percent Less\n\nForty percent detail.\n\n"
            "## 3x Return\n\nThree x return detail.\n"
        )

        units = _units(markdown, {("Impact Figures",): {"merge_siblings": True}})

        self.assertEqual(len(units), 1)
        body = units[0].body
        self.assertIn("the following impact figures", body)
        for marker in ("Two x faster", "Forty percent", "Three x return"):
            self.assertIn(marker, body)

    def test_large_merge_enabled_parent_produces_distinct_section_ids_per_run(self):
        markdown = "# Services\n\n" + "\n\n".join(
            f"## Service {index}\n\nService {index} detail. " + ("Detail word. " * 40)
            for index in range(1, 9)
        )

        units = _units(markdown, {("Services",): {"merge_siblings": True}})

        self.assertLess(len(units), 8)
        section_ids = {unit.section_id for unit in units}
        self.assertGreater(len(section_ids), 1)

    def test_chunk_id_is_stable_across_an_unrelated_section_edit(self):
        version_1 = (
            "# Alpha\n\n## A1\n\nOriginal alpha text.\n\n"
            "# Beta\n\n## B1\n\nBeta text unchanged.\n"
        )
        version_2 = (
            "# Alpha\n\n## A1\n\nCHANGED alpha text, now completely different.\n\n"
            "# Beta\n\n## B1\n\nBeta text unchanged.\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            document_v1 = _write_document(tmp_path, "doc.md", version_1)
            chunks_v1 = {chunk["section_path"]: chunk["chunk_id"] for chunk in build_chunks([document_v1])}
            document_v2 = _write_document(tmp_path, "doc.md", version_2)
            chunks_v2 = {chunk["section_path"]: chunk["chunk_id"] for chunk in build_chunks([document_v2])}

        self.assertEqual(chunks_v1["Beta > B1"], chunks_v2["Beta > B1"])
        self.assertNotEqual(chunks_v1["Alpha > A1"], chunks_v2["Alpha > A1"])

    def test_front_matter_is_excluded_and_first_chunk_starts_at_first_h1(self):
        document_text = (
            "---\ntitle: Sample\nstatus: published\n---\n"
            "# TurnB\n\n## Who\n\nBody text about TurnB.\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            document = _write_document(tmp_path, "doc.md", document_text)
            chunks = build_chunks([document])

        self.assertTrue(chunks)
        for chunk in chunks:
            self.assertNotIn("title: Sample", chunk["content"])
            self.assertNotIn("status: published", chunk["content"])
        self.assertTrue(chunks[0]["section_path"].startswith("TurnB"))

    def test_chunk_title_uses_specific_section_path(self):
        document_text = "# TurnB\n\n## White Box Clarity\n\nExplainable recommendations.\n"
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            document = _write_document(tmp_path, "doc.md", document_text)
            chunks = build_chunks([document])

        self.assertEqual(chunks[0]["title"], "TurnB > White Box Clarity")
        self.assertNotEqual(chunks[0]["title"], document.title)

    def test_unterminated_front_matter_fails_clearly(self):
        document_text = "---\ntitle: Sample\n\n# TurnB\n\nBody.\n"
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            document = _write_document(tmp_path, "doc.md", document_text)
            with self.assertRaisesRegex(ValueError, "front matter"):
                build_chunks([document])

    def test_section_overrides_validation(self):
        with self.assertRaises(ValueError):
            _validated_section_overrides([{"product": "ScanB"}], "doc")
        with self.assertRaises(ValueError):
            _validated_section_overrides([{"path": ["ScanB"], "bogus_key": "x"}], "doc")
        with self.assertRaises(ValueError):
            _validated_section_overrides([{"path": []}], "doc")

        overrides = _validated_section_overrides(
            [{"path": ["ScanB"], "product": "ScanB", "merge_siblings": True}], "doc"
        )
        self.assertEqual(overrides[0]["path"], ("ScanB",))
        self.assertEqual(overrides[0]["product"], "ScanB")
        self.assertTrue(overrides[0]["merge_siblings"])

    def test_build_rejects_override_for_unknown_heading(self):
        document_text = "# TurnB\n\n## Who We Are\n\nBody.\n"
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            document = _write_document(
                tmp_path,
                "doc.md",
                document_text,
                section_overrides=({"path": ("TurnB", "Missing")},),
            )
            with self.assertRaisesRegex(ValueError, "unknown headings"):
                build_chunks([document])


if __name__ == "__main__":
    unittest.main()
