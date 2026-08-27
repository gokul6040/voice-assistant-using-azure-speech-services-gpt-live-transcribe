"""Build a deterministic vector snapshot and upload approved company knowledge."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import yaml
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_ROOT = ROOT / "knowledge"
DEFAULT_MANIFEST = KNOWLEDGE_ROOT / "manifest.json"
DEFAULT_SNAPSHOT = KNOWLEDGE_ROOT / "processed" / "turnb-chunks.jsonl"
VECTOR_DIMENSIONS = 3072
CHUNK_TOKEN_TARGET = 700
CHUNK_TOKEN_MAX = 800
OVERLAP_TOKENS = 60
EMBEDDING_BATCH_SIZE = 16
UPLOAD_BATCH_SIZE = 100

_KNOWN_OVERRIDE_KEYS = {
    "product",
    "industry",
    "use_case",
    "document_type",
    "claim_type",
    "merge_siblings",
}
_OVERRIDE_STRING_KEYS = ("product", "industry", "use_case", "document_type", "claim_type")

_TOKEN_ENCODING: Any = None


def _token_encoding() -> Any:
    global _TOKEN_ENCODING
    if _TOKEN_ENCODING is None:
        import tiktoken

        _TOKEN_ENCODING = tiktoken.get_encoding("cl100k_base")
    return _TOKEN_ENCODING


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_token_encoding().encode(text))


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
    section_overrides: tuple[dict[str, Any], ...] = ()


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


def _validated_section_overrides(raw: Any, document_id: str) -> tuple[dict[str, Any], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError(f"section_overrides for {document_id} must be an array.")

    overrides: list[dict[str, Any]] = []
    for position, item in enumerate(raw, 1):
        if not isinstance(item, dict):
            raise ValueError(f"section_overrides[{position}] for {document_id} must be an object.")
        path_raw = item.get("path")
        if (
            not isinstance(path_raw, list)
            or not path_raw
            or not all(isinstance(part, str) and part.strip() for part in path_raw)
        ):
            raise ValueError(
                f"section_overrides[{position}] for {document_id} must have a non-empty array "
                "of non-empty heading strings as 'path'."
            )
        unknown_keys = set(item.keys()) - {"path"} - _KNOWN_OVERRIDE_KEYS
        if unknown_keys:
            raise ValueError(
                f"section_overrides[{position}] for {document_id} has unknown keys: "
                f"{sorted(unknown_keys)}"
            )

        payload: dict[str, Any] = {"path": tuple(part.strip() for part in path_raw)}
        for key in _OVERRIDE_STRING_KEYS:
            if key in item:
                value = str(item[key] or "").strip()
                if not value:
                    raise ValueError(
                        f"section_overrides[{position}] for {document_id}: {key} must not be empty."
                    )
                payload[key] = value
        if "merge_siblings" in item:
            if not isinstance(item["merge_siblings"], bool):
                raise ValueError(
                    f"section_overrides[{position}] for {document_id}: "
                    "merge_siblings must be a boolean."
                )
            payload["merge_siblings"] = item["merge_siblings"]
        overrides.append(payload)
    return tuple(overrides)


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
                section_overrides=_validated_section_overrides(
                    item.get("section_overrides"), document_id
                ),
            )
        )
    return documents


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_FRONT_MATTER_RE = re.compile(r"\A---[ \t]*\n(.*?\n)---[ \t]*\n", re.DOTALL)
_THEMATIC_BREAK_RE = re.compile(r"^[-_*]{3,}$")


def _strip_front_matter(text: str, *, source_path: str) -> str:
    """Detect, validate, and remove an opening YAML front-matter block."""
    if not text.startswith("---"):
        return text
    match = _FRONT_MATTER_RE.match(text)
    if not match:
        raise ValueError(
            f"Unterminated YAML front matter in {source_path}: expected a closing '---' line."
        )
    try:
        parsed = yaml.safe_load(match.group(1))
    except yaml.YAMLError as exc:
        raise ValueError(f"Malformed YAML front matter in {source_path}: {exc}") from exc
    if parsed is not None and not isinstance(parsed, dict):
        raise ValueError(
            f"Front matter in {source_path} must be a mapping of key: value pairs."
        )
    return text[match.end() :]


# ---------------------------------------------------------------------------
# Heading tree
# ---------------------------------------------------------------------------

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass
class HeadingNode:
    level: int
    heading: str
    path: tuple[str, ...]
    body: str = ""
    children: list["HeadingNode"] = field(default_factory=list)


def _parse_heading_tree(body_text: str) -> HeadingNode:
    root = HeadingNode(level=0, heading="", path=())
    stack: list[HeadingNode] = [root]
    pending_lines: list[str] = []

    def flush_body() -> None:
        text = "\n".join(pending_lines).strip()
        pending_lines.clear()
        if not text:
            return
        node = stack[-1]
        node.body = f"{node.body}\n\n{text}".strip() if node.body else text

    for line in body_text.split("\n"):
        if _THEMATIC_BREAK_RE.match(line.strip()):
            continue
        match = _HEADING_RE.match(line)
        if not match:
            pending_lines.append(line)
            continue
        flush_body()
        level = len(match.group(1))
        heading = match.group(2).strip()
        while stack[-1].level >= level:
            stack.pop()
        parent = stack[-1]
        node = HeadingNode(level=level, heading=heading, path=parent.path + (heading,))
        parent.children.append(node)
        stack.append(node)
    flush_body()
    return root


def _heading_paths(root: HeadingNode) -> set[tuple[str, ...]]:
    paths: set[tuple[str, ...]] = set()

    def visit(node: HeadingNode) -> None:
        for child in node.children:
            paths.add(child.path)
            visit(child)

    visit(root)
    return paths


def _render_node(node: HeadingNode, *, include_self_heading: bool = True) -> str:
    parts: list[str] = []
    if include_self_heading and node.level > 0:
        parts.append(f"{'#' * node.level} {node.heading}")
    if node.body:
        parts.append(node.body)
    for child in node.children:
        rendered = _render_node(child, include_self_heading=True)
        if rendered:
            parts.append(rendered)
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Metadata resolution (cascading, path-based section_overrides)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedMetadata:
    product: str
    industry: str
    use_case: str
    document_type: str
    claim_type: str = ""
    merge_siblings: bool = False


def _overrides_by_path(
    section_overrides: Sequence[dict[str, Any]]
) -> dict[tuple[str, ...], dict[str, Any]]:
    result: dict[tuple[str, ...], dict[str, Any]] = {}
    for override in section_overrides:
        path = tuple(override["path"])
        # Two entries may target the same heading path; merge them so a later
        # entry cannot silently discard keys set by an earlier one.
        result.setdefault(path, {}).update(
            {k: v for k, v in override.items() if k != "path"}
        )
    return result


def _resolve_metadata(
    path: tuple[str, ...],
    *,
    document_defaults: ResolvedMetadata,
    overrides_by_path: dict[tuple[str, ...], dict[str, Any]],
) -> ResolvedMetadata:
    resolved: dict[str, Any] = {
        "product": document_defaults.product,
        "industry": document_defaults.industry,
        "use_case": document_defaults.use_case,
        "document_type": document_defaults.document_type,
        "claim_type": document_defaults.claim_type,
        "merge_siblings": document_defaults.merge_siblings,
    }
    for depth in range(1, len(path) + 1):
        override = overrides_by_path.get(path[:depth])
        if override:
            resolved.update(override)
    return ResolvedMetadata(**resolved)


def _metadata_key(metadata: ResolvedMetadata) -> tuple[str, str, str, str, str]:
    return (
        metadata.product,
        metadata.industry,
        metadata.use_case,
        metadata.document_type,
        metadata.claim_type,
    )


# ---------------------------------------------------------------------------
# Chunk formation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChunkUnit:
    section_path_parts: tuple[str, ...]
    section_id: str
    body: str
    metadata: ResolvedMetadata


def _slugify(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text or "section"


def _section_path_string(parts: tuple[str, ...]) -> str:
    return " > ".join(parts)


def _section_id(document_id: str, parts: tuple[str, ...]) -> str:
    return "--".join([document_id, *(_slugify(part) for part in parts)])


def _section_id_for_range(
    document_id: str, parent_path: tuple[str, ...], first_heading: str, last_heading: str
) -> str:
    base = "--".join([document_id, *(_slugify(part) for part in parent_path)])
    tail = _slugify(first_heading)
    if first_heading != last_heading:
        tail = f"{tail}-to-{_slugify(last_heading)}"
    return f"{base}--{tail}"


def _make_unit(
    section_path_parts: tuple[str, ...],
    section_id: str,
    body: str,
    resolve: Callable[[tuple[str, ...]], ResolvedMetadata],
) -> ChunkUnit:
    return ChunkUnit(
        section_path_parts=section_path_parts,
        section_id=section_id,
        body=body,
        metadata=resolve(section_path_parts),
    )


def _make_intro_unit(
    node: HeadingNode, resolve: Callable[[tuple[str, ...]], ResolvedMetadata], document_id: str
) -> ChunkUnit:
    return _make_unit(node.path, _section_id(document_id, node.path), node.body, resolve)


def _make_atomic_unit(
    node: HeadingNode, resolve: Callable[[tuple[str, ...]], ResolvedMetadata], document_id: str
) -> ChunkUnit:
    return _make_unit(
        node.path, _section_id(document_id, node.path), _render_node(node), resolve
    )


def _make_merged_unit(
    run: list[HeadingNode],
    parent: HeadingNode,
    resolve: Callable[[tuple[str, ...]], ResolvedMetadata],
    document_id: str,
) -> ChunkUnit:
    body = "\n\n".join(_render_node(child) for child in run)
    section_id = _section_id_for_range(document_id, parent.path, run[0].heading, run[-1].heading)
    return _make_unit(parent.path, section_id, body, resolve)


def _process_parent(
    parent: HeadingNode,
    resolve: Callable[[tuple[str, ...]], ResolvedMetadata],
    *,
    document_id: str,
) -> list[ChunkUnit]:
    units: list[ChunkUnit] = []
    resolved_parent = resolve(parent.path)

    # A lead-in sentence such as "The materials list the following impact figures:"
    # is meaningless on its own and competes with the chunks that hold the actual
    # content. Where the children are being merged anyway, fold it into the first
    # merged run instead of emitting it as a standalone fragment.
    intro_body = parent.body.strip()
    pending_intro = ""
    if intro_body and parent.children and resolved_parent.merge_siblings:
        pending_intro = intro_body
    elif intro_body:
        units.append(_make_intro_unit(parent, resolve, document_id))

    if not parent.children:
        return units

    if resolved_parent.document_type == "case-study":
        # Every direct child is an independent atomic retrieval unit, whether or
        # not it has sub-headings of its own (a case study never merges with a
        # sibling case study, and never gets split apart from its own subsections).
        for child in parent.children:
            units.append(_make_atomic_unit(child, resolve, document_id))
        return units

    prefix_tokens = count_tokens(_section_path_string(parent.path))
    intro_tokens = count_tokens(pending_intro) if pending_intro else 0
    children = parent.children
    index = 0
    total = len(children)
    while index < total:
        child = children[index]
        if child.children:
            units.extend(_process_parent(child, resolve, document_id=document_id))
            index += 1
            continue
        if not resolved_parent.merge_siblings:
            units.append(_make_atomic_unit(child, resolve, document_id))
            index += 1
            continue

        run = [child]
        run_key = _metadata_key(resolve(child.path))
        next_index = index + 1
        while next_index < total:
            candidate = children[next_index]
            if candidate.children:
                break
            if _metadata_key(resolve(candidate.path)) != run_key:
                break
            trial_body = "\n\n".join(_render_node(node) for node in run + [candidate])
            if count_tokens(trial_body) + prefix_tokens + intro_tokens > CHUNK_TOKEN_MAX:
                break
            run.append(candidate)
            next_index += 1

        unit = _make_merged_unit(run, parent, resolve, document_id)
        if pending_intro:
            # The lead-in belongs with the content it introduces, and the merged
            # unit already carries the parent's own path and identity.
            unit = ChunkUnit(
                section_path_parts=unit.section_path_parts,
                section_id=unit.section_id,
                body=f"{pending_intro}\n\n{unit.body}",
                metadata=unit.metadata,
            )
            pending_intro = ""
            intro_tokens = 0
        units.append(unit)
        index = next_index

    if pending_intro:
        units.insert(0, _make_intro_unit(parent, resolve, document_id))

    return units


# ---------------------------------------------------------------------------
# Oversized-unit splitting: paragraph -> sentence -> token-window fallback
# ---------------------------------------------------------------------------

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def _split_by_token_window(text: str, *, prefix_tokens: int) -> list[str]:
    encoding = _token_encoding()
    tokens = encoding.encode(text)
    window = max(1, CHUNK_TOKEN_MAX - prefix_tokens)
    return [
        encoding.decode(tokens[start : start + window]) for start in range(0, len(tokens), window)
    ]


def _split_sentences_or_tokens(text: str, *, prefix_tokens: int) -> list[str]:
    sentences = [part for part in _SENTENCE_SPLIT_RE.split(text) if part.strip()]
    if len(sentences) <= 1:
        return _split_by_token_window(text, prefix_tokens=prefix_tokens)

    pieces: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for sentence in sentences:
        sentence_tokens = count_tokens(sentence)
        if sentence_tokens + prefix_tokens > CHUNK_TOKEN_MAX:
            if current:
                pieces.append(" ".join(current))
                current, current_tokens = [], 0
            pieces.extend(_split_by_token_window(sentence, prefix_tokens=prefix_tokens))
            continue
        if current and current_tokens + sentence_tokens + prefix_tokens > CHUNK_TOKEN_MAX:
            pieces.append(" ".join(current))
            current, current_tokens = [], 0
        current.append(sentence)
        current_tokens += sentence_tokens
    if current:
        pieces.append(" ".join(current))
    return pieces


def _split_paragraphs_with_overlap(text: str, *, prefix_tokens: int) -> list[str]:
    paragraphs = [part for part in re.split(r"\n\s*\n", text) if part.strip()]
    if len(paragraphs) <= 1:
        return _split_sentences_or_tokens(text, prefix_tokens=prefix_tokens)

    pieces: list[str] = []
    current: list[str] = []
    current_tokens = 0

    def flush() -> None:
        nonlocal current, current_tokens
        if not current:
            return
        pieces.append("\n\n".join(current))
        overlap: list[str] = []
        overlap_tokens = 0
        for paragraph in reversed(current):
            paragraph_tokens = count_tokens(paragraph)
            if overlap and overlap_tokens + paragraph_tokens > OVERLAP_TOKENS:
                break
            overlap.insert(0, paragraph)
            overlap_tokens += paragraph_tokens
        current = overlap
        current_tokens = overlap_tokens

    for paragraph in paragraphs:
        paragraph_tokens = count_tokens(paragraph)
        if paragraph_tokens + prefix_tokens > CHUNK_TOKEN_MAX:
            flush()
            pieces.extend(_split_sentences_or_tokens(paragraph, prefix_tokens=prefix_tokens))
            current, current_tokens = [], 0
            continue
        if current and current_tokens + paragraph_tokens + prefix_tokens > CHUNK_TOKEN_MAX:
            flush()
        current.append(paragraph)
        current_tokens += paragraph_tokens
    flush()
    return [piece for piece in pieces if piece.strip()]


def _split_oversized_unit(unit: ChunkUnit) -> list[ChunkUnit]:
    prefix_tokens = count_tokens(_section_path_string(unit.section_path_parts))
    if count_tokens(unit.body) + prefix_tokens <= CHUNK_TOKEN_MAX:
        return [unit]
    pieces = _split_paragraphs_with_overlap(unit.body, prefix_tokens=prefix_tokens)
    return [
        ChunkUnit(unit.section_path_parts, unit.section_id, piece, unit.metadata)
        for piece in pieces
        if piece.strip()
    ]


# ---------------------------------------------------------------------------
# Stable chunk IDs
# ---------------------------------------------------------------------------


def _normalize_for_hash(text: str) -> str:
    return unicodedata.normalize("NFC", _normalize_text(text))


def _chunk_id(document_id: str, section_path_string: str, body: str) -> str:
    content_hash = hashlib.sha256(_normalize_for_hash(body).encode("utf-8")).hexdigest()
    identity = "\n".join(
        [document_id, _normalize_for_hash(section_path_string), content_hash]
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def build_chunks(documents: Sequence[SourceDocument]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for document in documents:
        raw_text = document.path.read_text(encoding="utf-8-sig")
        text = _normalize_text(raw_text)
        body_text = _strip_front_matter(text, source_path=str(document.path))
        root = _parse_heading_tree(body_text)
        if not root.children and not root.body.strip():
            raise ValueError(f"Knowledge document is empty: {document.path}")

        overrides_by_path = _overrides_by_path(document.section_overrides)
        unknown_override_paths = set(overrides_by_path) - _heading_paths(root)
        if unknown_override_paths:
            formatted = ", ".join(
                _section_path_string(path) for path in sorted(unknown_override_paths)
            )
            raise ValueError(
                f"section_overrides for {document.document_id} reference unknown headings: "
                f"{formatted}"
            )
        document_defaults = ResolvedMetadata(
            product=document.product,
            industry=document.industry,
            use_case=document.use_case,
            document_type=document.document_type,
        )

        def resolve(path: tuple[str, ...]) -> ResolvedMetadata:
            return _resolve_metadata(
                path, document_defaults=document_defaults, overrides_by_path=overrides_by_path
            )

        units = _process_parent(root, resolve, document_id=document.document_id)

        pieces: list[tuple[ChunkUnit, int, int]] = []
        for unit in units:
            split = _split_oversized_unit(unit)
            for piece_index, piece in enumerate(split, start=1):
                pieces.append((piece, piece_index, len(split)))

        if not pieces:
            raise ValueError(f"Knowledge document produced no chunks: {document.path}")

        for unit, piece_index, piece_count in pieces:
            section_path_string = _section_path_string(unit.section_path_parts)
            base_chunk_id = _chunk_id(document.document_id, section_path_string, unit.body)
            chunk_id = (
                base_chunk_id if piece_count == 1 else f"{base_chunk_id}--{piece_index:02d}"
            )
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": document.document_id,
                    "section_id": unit.section_id,
                    "section_path": section_path_string,
                    # Semantic ranking gives the title field the highest priority.
                    # A document-wide title repeated on every chunk carries almost
                    # no ranking signal, while the resolved heading path describes
                    # exactly what this chunk can answer.
                    "title": section_path_string or document.title,
                    "content": unit.body,
                    "product": unit.metadata.product,
                    "industry": unit.metadata.industry,
                    "use_case": unit.metadata.use_case,
                    "document_type": unit.metadata.document_type,
                    "claim_type": unit.metadata.claim_type,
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
            f"Title: {item['title']}\nProduct: {item['product']}\n"
            f"Industry: {item['industry'] or 'General'}\n"
            f"Use case: {item['use_case'] or 'General'}\n"
            f"Content type: {item['document_type']}\n"
            f"Claim type: {item['claim_type'] or 'Informational'}\n\n"
            f"{item['content']}"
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


# ---------------------------------------------------------------------------
# --chunks-only local preview (no embeddings, no Azure calls)
# ---------------------------------------------------------------------------


def _print_chunks_summary(chunks: Sequence[dict[str, Any]]) -> None:
    document_count = len({chunk["document_id"] for chunk in chunks})
    print(f"Documents: {document_count}")
    print(f"Chunks: {len(chunks)}")
    print()

    def _print_breakdown(title: str, key: str) -> None:
        print(title)
        print("-" * len(title))
        counts = Counter(chunk[key] or "(none)" for chunk in chunks)
        for value, count in counts.most_common():
            print(f"{value:<30} {count}")
        print()

    _print_breakdown("Product breakdown", "product")
    _print_breakdown("Document type breakdown", "document_type")

    print("Top-level sections")
    print("-------------------")
    top_level_counts = Counter(
        (chunk["section_path"].split(" > ", 1)[0] if chunk["section_path"] else "(root)")
        for chunk in chunks
    )
    for section, count in top_level_counts.most_common():
        print(f"{section:<30} {count}")
    print()


def _print_chunk_detail(chunk: dict[str, Any], index: int) -> None:
    preview = " ".join(chunk["content"].split())[:120]
    tokens = count_tokens(chunk["section_path"] + "\n\n" + chunk["content"])
    print(f"[CHUNK {index:03d}]")
    print(f"section:     {chunk['section_path'] or '(root)'}")
    print(f"section_id:  {chunk['section_id']}")
    print(f"product:     {chunk['product']}")
    print(f"doc_type:    {chunk['document_type']}")
    print(f"tokens:      {tokens}")
    print(f"claim_type:  {chunk['claim_type'] or '-'}")
    print(f"preview:     {preview}")
    print()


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
    parser.add_argument("--chunks-only", action="store_true")
    parser.add_argument("--chunks-output", type=Path, default=None)
    parser.add_argument("--search-endpoint", default=_env("AZURE_SEARCH_ENDPOINT"))
    parser.add_argument("--search-index", default=_env("AZURE_SEARCH_INDEX") or "turnb-knowledge")
    parser.add_argument("--search-key", default=_env("AZURE_SEARCH_ADMIN_KEY"))
    args = parser.parse_args()

    try:
        if args.chunks_only:
            documents = load_manifest(args.manifest.resolve())
            chunks = build_chunks(documents)
            _print_chunks_summary(chunks)
            for index, chunk in enumerate(chunks, start=1):
                _print_chunk_detail(chunk, index)
            if args.chunks_output:
                write_snapshot(args.chunks_output.resolve(), chunks)
                print(f"Wrote chunk preview: {args.chunks_output.resolve()}")
            return 0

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
