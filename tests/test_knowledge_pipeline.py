import json
import tempfile
import unittest
from pathlib import Path

from scripts.index_company_knowledge import (
    MAX_CHUNK_CHARACTERS,
    VECTOR_DIMENSIONS,
    chunk_text,
    load_snapshot,
    write_snapshot,
)


ROOT = Path(__file__).resolve().parents[1]


class KnowledgePipelineTests(unittest.TestCase):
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

    def test_chunker_bounds_long_content_and_retains_all_unique_sections(self):
        text = "\n\n".join(
            ["First approved paragraph.", "x" * (MAX_CHUNK_CHARACTERS + 500), "End."]
        )

        chunks = chunk_text(text)

        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(len(chunk) <= MAX_CHUNK_CHARACTERS for chunk in chunks))
        self.assertIn("First approved paragraph.", chunks[0])
        self.assertTrue(any("End." in chunk for chunk in chunks))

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


if __name__ == "__main__":
    unittest.main()
