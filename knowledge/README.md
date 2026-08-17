# TurnB and ScanB knowledge

Only approved facts belong in this directory. No real company claims are included in
the repository because the source material has not been provided yet.

1. Put normalized UTF-8 Markdown or text files in `knowledge/source/`.
2. Copy `manifest.example.json` to `manifest.json` and replace every placeholder.
3. Mark a document `customer-facing` and `published` only after it is approved for
   spoken customer answers. Internal, draft, and archived material is indexed but is
   excluded from runtime retrieval by the default filter.
4. Build the vector snapshot and upload it using `scripts/index_company_knowledge.py`.

The processed JSONL snapshot contains the original approved text and embedding
vectors. It is intentionally excluded from Git. Back it up in an access-controlled
location before deleting Azure AI Search; this allows a later service recreation
without paying to embed unchanged content again.

PDF, PowerPoint, and Word files must first be converted and reviewed as Markdown or
plain text. The ingestion script deliberately rejects formats it cannot parse
reliably instead of silently indexing broken or missing text.
