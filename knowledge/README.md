# TurnB and ScanB knowledge

Only approved facts belong in this directory. The active source and manifest are
local, deployment-controlled files and are intentionally excluded from Git.

1. Put normalized UTF-8 Markdown or text files in `knowledge/source/`.
2. Copy `manifest.example.json` to `manifest.json` and replace every placeholder.
3. Mark a document `customer-facing` and `published` only after it is approved for
   spoken customer answers. Internal, draft, and archived material is indexed but is
   excluded from runtime retrieval by the default filter.
4. Build the vector snapshot and upload it using `scripts/index_company_knowledge.py`.

Use section overrides to attach the narrowest accurate metadata to each heading:

- `product` distinguishes TurnB from ScanB.
- `industry` is populated only when a section is industry-specific.
- `use_case` describes the business question the section can answer.
- `document_type` separates company information, capabilities, case studies, and
  operational information.
- `claim_type: impact-claim` marks quantitative, outcome, and case-study claims so
  generated answers qualify them rather than presenting them as guarantees.
- `merge_siblings` is reserved for short child sections that form one coherent
  retrieval unit.

The ingestion script rejects section overrides that do not match a real Markdown
heading. Runtime retrieval applies `status eq 'published' and audience eq
'customer-facing'` before results can enter the answer context. Product, industry,
use-case, and tag fields support lexical search and filtering; document and claim
types support filtering and faceting. The retrieval metadata is also included in
embedding context. Avoid overly narrow runtime filters unless evaluations show a
clear benefit.

The processed JSONL snapshot contains the original approved text and embedding
vectors. It is intentionally excluded from Git. Back it up in an access-controlled
location before deleting Azure AI Search; this allows a later service recreation
without paying to embed unchanged content again.

PDF, PowerPoint, and Word files must first be converted and reviewed as Markdown or
plain text. The ingestion script deliberately rejects formats it cannot parse
reliably instead of silently indexing broken or missing text.
