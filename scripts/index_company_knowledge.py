"""Build a deterministic vector snapshot and upload approved company knowledge."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_ROOT = ROOT / "knowledge"
DEFAULT_MANIFEST = KNOWLEDGE_ROOT / "manifest.json"
DEFAULT_SNAPSHOT = KNOWLEDGE_ROOT / "processed" / "turnb-chunks.jsonl"
VECTOR_DIMENSIONS = 3072
MAX_CHUNK_CHARACTERS = 2_800
OVERLAP_CHARACTERS = 350
EMBEDDING_BATCH_SIZE = 16
UPLOAD_BATCH_SIZE = 100


@dataclass(frozen=True)
class SourceDocument:
    path: Path
    source_path: str
    document_id: str
    title: str
    product: str
    industry: str
    use_case: str
    document_type: str
    tags: tuple[str, ...]
    language: str
    audience: str
    status: str
    version: str
    last_updated: str


def _required(value: Any, name: str) -> str:
    cleaned = str(value or "").strip()
    if not cleaned:
        raise ValueError(f"Missing required manifest value: {name}")
    return cleaned


def _safe_source_path(raw_path: Any) -> tuple[Path, str]:
    relative = Path(_required(raw_path, "path"))
    if relative.is_absolute():
        raise ValueError("Manifest document paths must be relative to knowledge/.")
    resolved = (KNOWLEDGE_ROOT / relative).resolve()
    try:
        resolved.relative_to(KNOWLEDGE_ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"Document path escapes knowledge/: {relative}") from exc
    if resolved.suffix.lower() not in {".md", ".txt"}:
        raise ValueError(
            f"Unsupported source format {resolved.suffix!r}; normalize it to .md or .txt."
        )
    if not resolved.is_file():
        raise ValueError(f"Knowledge document not found: {resolved}")
    return resolved, relative.as_posix()


def _validated_document_id(value: Any) -> str:
    document_id = _required(value, "document_id")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", document_id):
        raise ValueError(
            "document_id may contain only letters, digits, underscores, and hyphens."
        )
    return document_id


def _validated_timestamp(value: Any, document_id: str) -> str:
    timestamp = _required(value, "last_updated")
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(
            f"last_updated for {document_id} must be an ISO 8601 timestamp."
        ) from exc
    if parsed.tzinfo is None:
        raise ValueError(f"last_updated for {document_id} must include a timezone.")
    return timestamp


def load_manifest(path: Path) -> list[SourceDocument]:
    if not path.is_file():
        raise ValueError(
            f"Manifest not found: {path}. Copy knowledge/manifest.example.json to "
            "knowledge/manifest.json and add approved documents."
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw.get("documents") if isinstance(raw, dict) else None
    if not isinstance(items, list) or not items:
        raise ValueError("The manifest must contain a non-empty documents array.")

    documents: list[SourceDocument] = []
    document_ids: set[str] = set()
    for position, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise ValueError(f"documents[{position}] must be an object.")
        path_value, source_path = _safe_source_path(item.get("path"))
        document_id = _validated_document_id(item.get("document_id"))
        if document_id in document_ids:
            raise ValueError(f"Duplicate document_id: {document_id}")
        document_ids.add(document_id)

        tags_raw = item.get("tags", [])
        if not isinstance(tags_raw, list):
            raise ValueError(f"tags for {document_id} must be an array.")
        tags = tuple(dict.fromkeys(str(tag).strip() for tag in tags_raw if str(tag).strip()))
        audience = _required(item.get("audience"), "audience")
        status = _required(item.get("status"), "status")
        if audience not in {"customer-facing", "internal"}:
            raise ValueError(
                f"audience for {document_id} must be customer-facing or internal."
            )
        if status not in {"published", "draft", "archived"}:
            raise ValueError(
                f"status for {document_id} must be published, draft, or archived."
            )

        documents.append(
            SourceDocument(
                path=path_value,
                source_path=source_path,
                document_id=document_id,
                title=_required(item.get("title"), "title"),
                product=_required(item.get("product"), "product"),
                industry=str(item.get("industry", "") or "").strip(),
                use_case=str(item.get("use_case", "") or "").strip(),
                document_type=_required(item.get("document_type"), "document_type"),
                tags=tags,
                language=_required(item.get("language"), "language"),
                audience=audience,
                status=status,
                version=_required(item.get("version"), "version"),
                last_updated=_validated_timestamp(item.get("last_updated"), document_id),
            )
        )
    return documents


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str) -> list[str]:
    """Chunk on paragraph boundaries with bounded overlap for local context."""

    text = _normalize_text(text)
    if not text:
        return []
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_length = 0

    def flush() -> None:
        nonlocal current, current_length
        if not current:
            return
        chunk = "\n\n".join(current).strip()
        chunks.append(chunk)
        overlap: list[str] = []
        overlap_length = 0
        for paragraph in reversed(current):
            if overlap and overlap_length + len(paragraph) + 2 > OVERLAP_CHARACTERS:
                break
            overlap.insert(0, paragraph)
            overlap_length += len(paragraph) + 2
        current = overlap
        current_length = len("\n\n".join(current))

    for paragraph in paragraphs:
        if len(paragraph) > MAX_CHUNK_CHARACTERS:
            flush()
            start = 0
            while start < len(paragraph):
                end = min(start + MAX_CHUNK_CHARACTERS, len(paragraph))
                chunks.append(paragraph[start:end].strip())
                if end == len(paragraph):
                    break
                start = max(start + 1, end - OVERLAP_CHARACTERS)
            current = []
            current_length = 0
            continue

        added = len(paragraph) + (2 if current else 0)
        if current and current_length + added > MAX_CHUNK_CHARACTERS:
            flush()
        current.append(paragraph)
        current_length = len("\n\n".join(current))
    flush()
    return list(dict.fromkeys(chunk for chunk in chunks if chunk))


def build_chunks(documents: Sequence[SourceDocument]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for document in documents:
        text = document.path.read_text(encoding="utf-8-sig")
        parts = chunk_text(text)
        if not parts:
            raise ValueError(f"Knowledge document is empty: {document.path}")
        for position, content in enumerate(parts, 1):
            identity = "\0".join(
                (document.document_id, document.version, str(position), content)
            )
            chunk_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": document.document_id,
                    "title": document.title,
                    "content": content,
                    "product": document.product,
                    "industry": document.industry,
                    "use_case": document.use_case,
                    "document_type": document.document_type,
                    "tags": list(document.tags),
                    "language": document.language,
                    "audience": document.audience,
                    "status": document.status,
                    "version": document.version,
                    "source_name": document.path.name,
                    "source_path": document.source_path,
                    "last_updated": document.last_updated,
                }
            )
    return chunks


def _azure_openai_base_url(endpoint: str) -> str:
    cleaned = endpoint.strip().rstrip("/")
    return cleaned + "/" if cleaned.lower().endswith("/openai/v1") else cleaned + "/openai/v1/"


def add_embeddings(
    chunks: list[dict[str, Any]],
    *,
    endpoint: str,
    api_key: str,
    deployment: str,
) -> None:
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=_azure_openai_base_url(endpoint))
    for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        batch = chunks[start : start + EMBEDDING_BATCH_SIZE]
        inputs = [
            f"Title: {item['title']}\nProduct: {item['product']}\n\n{item['content']}"
            for item in batch
        ]
        response = client.embeddings.create(
            model=deployment,
            input=inputs,
            dimensions=VECTOR_DIMENSIONS,
        )
        returned = sorted(response.data, key=lambda item: item.index)
        if len(returned) != len(batch):
            raise RuntimeError("Azure OpenAI returned an incomplete embedding batch.")
        for chunk, embedding_item in zip(batch, returned):
            vector = list(embedding_item.embedding)
            if len(vector) != VECTOR_DIMENSIONS:
                raise RuntimeError(
                    f"Embedding dimension mismatch: expected {VECTOR_DIMENSIONS}, got {len(vector)}."
                )
            chunk["content_vector"] = vector
        print(f"Embedded {min(start + len(batch), len(chunks))}/{len(chunks)} chunks")


def write_snapshot(path: Path, chunks: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")
    temporary.replace(path)


def load_snapshot(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"Snapshot not found: {path}")
    chunks: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            chunk = json.loads(line)
            vector = chunk.get("content_vector")
            if not isinstance(vector, list) or len(vector) != VECTOR_DIMENSIONS:
                raise ValueError(f"Invalid vector on snapshot line {line_number}.")
            chunks.append(chunk)
    if not chunks:
        raise ValueError("Snapshot contains no chunks.")
    return chunks


def upload_chunks(
    chunks: Sequence[dict[str, Any]],
    *,
    endpoint: str,
    index_name: str,
    admin_key: str,
) -> None:
    from azure.core.credentials import AzureKeyCredential
    from azure.search.documents import SearchClient

    client = SearchClient(endpoint, index_name, AzureKeyCredential(admin_key))
    desired_ids = {str(chunk["chunk_id"]) for chunk in chunks}
    for start in range(0, len(chunks), UPLOAD_BATCH_SIZE):
        batch = list(chunks[start : start + UPLOAD_BATCH_SIZE])
        results = client.upload_documents(documents=batch)
        failures = [result for result in results if not result.succeeded]
        if failures:
            details = "; ".join(
                f"{result.key}: {result.error_message}" for result in failures[:5]
            )
            raise RuntimeError(f"Azure AI Search rejected chunks: {details}")
        print(f"Uploaded {min(start + len(batch), len(chunks))}/{len(chunks)} chunks")

    existing_ids = {
        str(result["chunk_id"])
        for result in client.search(search_text="*", select=["chunk_id"])
        if result.get("chunk_id")
    }
    stale_ids = sorted(existing_ids - desired_ids)
    for start in range(0, len(stale_ids), UPLOAD_BATCH_SIZE):
        batch_ids = stale_ids[start : start + UPLOAD_BATCH_SIZE]
        results = client.delete_documents(
            documents=[{"chunk_id": chunk_id} for chunk_id in batch_ids]
        )
        failures = [result for result in results if not result.succeeded]
        if failures:
            details = "; ".join(
                f"{result.key}: {result.error_message}" for result in failures[:5]
            )
            raise RuntimeError(f"Could not remove stale Search chunks: {details}")
    if stale_ids:
        print(f"Removed {len(stale_ids)} stale chunks")


def _env(name: str) -> str:
    return str(os.getenv(name, "") or "").strip()


def _need(value: str, description: str) -> str:
    if not value:
        raise ValueError(f"Missing {description}.")
    return value


def main() -> int:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--reuse-snapshot", action="store_true")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--search-endpoint", default=_env("AZURE_SEARCH_ENDPOINT"))
    parser.add_argument("--search-index", default=_env("AZURE_SEARCH_INDEX") or "turnb-knowledge")
    parser.add_argument("--search-key", default=_env("AZURE_SEARCH_ADMIN_KEY"))
    args = parser.parse_args()

    try:
        if args.reuse_snapshot:
            chunks = load_snapshot(args.snapshot.resolve())
            print(f"Loaded {len(chunks)} chunks from {args.snapshot.resolve()}")
        else:
            documents = load_manifest(args.manifest.resolve())
            chunks = build_chunks(documents)
            add_embeddings(
                chunks,
                endpoint=_need(_env("AZURE_OPENAI_ENDPOINT"), "AZURE_OPENAI_ENDPOINT"),
                api_key=_need(_env("AZURE_OPENAI_API_KEY"), "AZURE_OPENAI_API_KEY"),
                deployment=_need(
                    _env("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
                    "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
                ),
            )
            write_snapshot(args.snapshot.resolve(), chunks)
            print(f"Wrote recreation snapshot: {args.snapshot.resolve()}")

        if not args.build_only:
            upload_chunks(
                chunks,
                endpoint=_need(args.search_endpoint, "--search-endpoint or AZURE_SEARCH_ENDPOINT"),
                index_name=_need(args.search_index, "--search-index or AZURE_SEARCH_INDEX"),
                admin_key=_need(args.search_key, "--search-key or AZURE_SEARCH_ADMIN_KEY"),
            )
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"Knowledge indexing failed: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
