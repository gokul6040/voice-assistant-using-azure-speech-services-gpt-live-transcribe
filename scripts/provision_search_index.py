"""Create or update the TurnB Azure AI Search index from its checked-in schema."""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCHEMA = ROOT / "infra" / "azure-search-index.json"
API_VERSION = "2025-09-01"


def _required(value: str | None, name: str) -> str:
    cleaned = str(value or "").strip()
    if not cleaned:
        raise SystemExit(f"Missing {name}.")
    return cleaned


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default=os.getenv("AZURE_SEARCH_ENDPOINT"))
    parser.add_argument("--admin-key", default=os.getenv("AZURE_SEARCH_ADMIN_KEY"))
    parser.add_argument("--index", default=os.getenv("AZURE_SEARCH_INDEX", "turnb-knowledge"))
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    args = parser.parse_args()

    endpoint = _required(args.endpoint, "--endpoint or AZURE_SEARCH_ENDPOINT").rstrip("/")
    admin_key = _required(args.admin_key, "--admin-key or AZURE_SEARCH_ADMIN_KEY")
    index_name = _required(args.index, "--index or AZURE_SEARCH_INDEX")
    schema_path = args.schema.resolve()
    if not schema_path.is_file():
        raise SystemExit(f"Index schema not found: {schema_path}")

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema["name"] = index_name
    encoded_name = urllib.parse.quote(index_name, safe="")
    url = f"{endpoint}/indexes/{encoded_name}?api-version={API_VERSION}"
    request = urllib.request.Request(
        url,
        data=json.dumps(schema).encode("utf-8"),
        method="PUT",
        headers={"Content-Type": "application/json", "api-key": admin_key},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print(f"Azure AI Search rejected the schema ({exc.code}): {detail}", file=sys.stderr)
        return 1

    print(f"Search index ready: {result.get('name', index_name)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
