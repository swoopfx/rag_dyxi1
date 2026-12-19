"""
Automated Vector Collection Initialization Helper for Enterprise Agentic RAG.

Creates (or verifies / recreates) the target vector collection and its 3-layer
payload indexes / property schema in Qdrant, Weaviate, or both based on the
selected provider (`--vector-db qdrant|weaviate|both`, `--interactive`, or `.env`
`VECTOR_DB_PROVIDER`).
"""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Indented under sys.path guard so auto-formatters (autopep8/isort) never hoist above sys.path.insert
if str(PROJECT_ROOT) in sys.path:
    from app.config import settings
    from app.ingestion.vector_stores.qdrant_store import (
        DEFAULT_QDRANT_PAYLOAD_INDEXES,
        QdrantVectorStoreManager,
        _collection_exists as _qdrant_collection_exists,
        _init_qdrant_client,
        qdrant_models,
    )
    from app.ingestion.vector_stores.weaviate_store import (
        DEFAULT_WEAVIATE_PROPERTY_NAMES,
        WeaviateVectorStoreManager,
        _weaviate_collection_exists,
        normalize_weaviate_collection_name,
    )


SUPPORTED_PROVIDERS = ("qdrant", "weaviate", "both")
PROVIDER_ALIASES = {
    "qdrant": "qdrant",
    "weaviate": "weaviate",
    "weviate": "weaviate",
    "both": "both",
    "all": "both",
    "qdrant+weaviate": "both",
    "qdrant,weaviate": "both",
    "weaviate+qdrant": "both",
    "weaviate,qdrant": "both",
}

QDRANT_DISTANCE_ALIASES = {
    "COSINE": qdrant_models.Distance.COSINE,
    "DOT": qdrant_models.Distance.DOT,
    "DOT_PRODUCT": qdrant_models.Distance.DOT,
    "EUCLID": qdrant_models.Distance.EUCLID,
    "EUCLIDEAN": qdrant_models.Distance.EUCLID,
    "L2": qdrant_models.Distance.EUCLID,
    "MANHATTAN": qdrant_models.Distance.MANHATTAN,
}


def normalize_provider(raw_provider: Optional[str]) -> str:
    """Normalize and validate the selected vector database provider ('qdrant', 'weaviate', or 'both')."""
    if raw_provider is None or not str(raw_provider).strip():
        candidate = (
            settings.get_vector_db_provider()
            if hasattr(settings, "get_vector_db_provider")
            else str(getattr(settings, "VECTOR_DB_PROVIDER", "qdrant") or "qdrant")
        )
    else:
        candidate = str(raw_provider)

    cleaned = candidate.strip().lower()
    if cleaned in PROVIDER_ALIASES:
        return PROVIDER_ALIASES[cleaned]

    raise ValueError(
        f"Unsupported vector database provider '{candidate}'. "
        f"Choose one of: {', '.join(SUPPORTED_PROVIDERS)}."
    )


def resolve_qdrant_distance(raw_distance: Optional[str]) -> qdrant_models.Distance:
    """Resolve a Qdrant Distance enum from CLI/env input."""
    raw = str(
        raw_distance
        or getattr(settings, "QDRANT_DISTANCE_METRIC", "Cosine")
        or "Cosine"
    ).strip().upper()
    if raw in QDRANT_DISTANCE_ALIASES:
        return QDRANT_DISTANCE_ALIASES[raw]
    valid = ", ".join(sorted({"COSINE", "DOT", "EUCLID", "MANHATTAN"}))
    raise ValueError(
        f"Unsupported Qdrant distance metric '{raw_distance}'. Expected one of: {valid}.")


def build_cli_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for automated Qdrant / Weaviate collection creation."""
    parser = argparse.ArgumentParser(
        description=(
            "Create or verify the RAG vector collection and 3-layer indexes/schema "
            "for Qdrant, Weaviate, or both."
        )
    )
    parser.add_argument(
        "-v",
        "--vector-db",
        "--provider",
        dest="vector_db",
        default=None,
        help="Target vector database ('qdrant', 'weaviate', or 'both'). Defaults to .env VECTOR_DB_PROVIDER.",
    )
    parser.add_argument(
        "-c",
        "--collection",
        default=None,
        help="Target collection name (defaults to QDRANT_COLLECTION / WEAVIATE_COLLECTION from .env).",
    )
    parser.add_argument(
        "-d",
        "--dimension",
        "--dim",
        type=int,
        default=None,
        help=f"Embedding vector dimension (default from .env or {settings.EMBEDDING_DIMENSION}).",
    )
    parser.add_argument(
        "--distance",
        default=None,
        help="Distance metric override (e.g. Cosine, Dot, Euclid for Qdrant; cosine, dot, l2 for Weaviate).",
    )
    parser.add_argument(
        "--recreate",
        "--wipe",
        dest="recreate",
        action="store_true",
        help="Delete and recreate the collection if it already exists.",
    )
    parser.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Interactively select the vector database (qdrant/weaviate/both) and collection options.",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit machine-readable JSON output instead of the formatted banner.",
    )

    # Qdrant connection overrides
    qdrant_group = parser.add_argument_group("Qdrant connection options")
    qdrant_group.add_argument(
        "--qdrant-endpoint",
        "--qdrant-url",
        dest="qdrant_endpoint",
        default=None,
        help="Qdrant cluster/server URL (defaults to QDRANT_CLUSTER_ENDPOINT).",
    )
    qdrant_group.add_argument(
        "--qdrant-api-key",
        default=None,
        help="Qdrant API key (defaults to QDRANT_API_KEY).",
    )
    qdrant_group.add_argument(
        "--qdrant-local-path",
        default=None,
        help="Local Qdrant storage path fallback (defaults to QDRANT_LOCAL_PATH).",
    )
    qdrant_group.add_argument(
        "--no-local-fallback",
        action="store_true",
        help="Fail instead of falling back to local Qdrant storage if the remote endpoint is unreachable.",
    )

    # Weaviate connection overrides
    weaviate_group = parser.add_argument_group("Weaviate connection options")
    weaviate_group.add_argument(
        "--weaviate-url",
        default=None,
        help="Weaviate Cloud / HTTPS URL (defaults to WEAVIATE_URL).",
    )
    weaviate_group.add_argument(
        "--weaviate-api-key",
        default=None,
        help="Weaviate API key (defaults to WEAVIATE_API_KEY).",
    )
    weaviate_group.add_argument(
        "--weaviate-host",
        default=None,
        help="Weaviate HTTP host (defaults to WEAVIATE_HTTP_HOST).",
    )
    weaviate_group.add_argument(
        "--weaviate-port",
        type=int,
        default=None,
        help="Weaviate HTTP port (defaults to WEAVIATE_HTTP_PORT).",
    )
    weaviate_group.add_argument(
        "--weaviate-grpc-host",
        default=None,
        help="Weaviate gRPC host (defaults to WEAVIATE_GRPC_HOST).",
    )
    weaviate_group.add_argument(
        "--weaviate-grpc-port",
        type=int,
        default=None,
        help="Weaviate gRPC port (defaults to WEAVIATE_GRPC_PORT).",
    )

    return parser


def _prompt_interactive_options(args: argparse.Namespace) -> argparse.Namespace:
    """Prompt the user interactively for vector database selection and collection parameters."""
    default_provider = normalize_provider(args.vector_db)
    print("\nSelect Vector Database:")
    print("  1) qdrant")
    print("  2) weaviate")
    print("  3) both")
    raw_choice = input(
        f"Vector database [qdrant/weaviate/both] (default: {default_provider}): ").strip()
    if raw_choice in {"1", "q"}:
        provider = "qdrant"
    elif raw_choice in {"2", "w"}:
        provider = "weaviate"
    elif raw_choice in {"3", "b"}:
        provider = "both"
    elif raw_choice:
        provider = normalize_provider(raw_choice)
    else:
        provider = default_provider
    args.vector_db = provider

    if provider == "qdrant":
        default_col = args.collection or getattr(
            settings, "QDRANT_COLLECTION", "dyxi-stag") or "dyxi-stag"
        default_dist = args.distance or getattr(
            settings, "QDRANT_DISTANCE_METRIC", "Cosine") or "Cosine"
        col_prompt = f"Collection name (default: {default_col}): "
        dist_prompt = f"Distance metric (default: {default_dist}): "
    elif provider == "weaviate":
        raw_default = args.collection or getattr(
            settings, "WEAVIATE_COLLECTION", "DyxiStag") or "DyxiStag"
        default_col = normalize_weaviate_collection_name(raw_default)
        default_dist = args.distance or getattr(
            settings, "WEAVIATE_DISTANCE_METRIC", "cosine") or "cosine"
        col_prompt = f"Collection name (default: {default_col}): "
        dist_prompt = f"Distance metric (default: {default_dist}): "
    else:
        default_col = args.collection or ""
        default_dist = args.distance or ""
        col_prompt = "Shared collection name override (leave blank for .env QDRANT_COLLECTION & WEAVIATE_COLLECTION): "
        dist_prompt = "Distance metric override (leave blank for .env defaults): "

    col_input = input(col_prompt).strip()
    args.collection = col_input or default_col or None

    default_dim = args.dimension or getattr(
        settings, "EMBEDDING_DIMENSION", 1024)
    dim_input = input(f"Vector dimension (default: {default_dim}): ").strip()
    if dim_input:
        args.dimension = int(dim_input)
    elif args.dimension is None:
        args.dimension = int(default_dim)

    dist_input = input(dist_prompt).strip()
    args.distance = dist_input or default_dist or None

    if not args.recreate:
        recreate_input = input(
            "Recreate (wipe) collection if it already exists? [y/N]: ").strip().lower()
        args.recreate = recreate_input in {"y", "yes"}

    return args


def _init_strict_qdrant_client(
    endpoint: Optional[str],
    api_key: Optional[str],
    local_path: Optional[str],
    no_local_fallback: bool,
) -> tuple[Any, str]:
    """Initialize QdrantClient and describe the resolved target location."""
    if local_path is not None and endpoint is None:
        from qdrant_client import QdrantClient

        client = QdrantClient(path=local_path)
        return client, f"local ({local_path})"

    resolved_endpoint = endpoint or getattr(
        settings, "QDRANT_CLUSTER_ENDPOINT", None)
    resolved_api_key = api_key or getattr(settings, "QDRANT_API_KEY", None)
    resolved_local_path = (
        local_path or getattr(settings, "QDRANT_LOCAL_PATH",
                              "./qdrant_storage") or "./qdrant_storage"
    )
    resolved_timeout = float(
        getattr(settings, "QDRANT_TIMEOUT_SECONDS", 30.0) or 30.0)

    if resolved_endpoint and no_local_fallback:
        from qdrant_client import QdrantClient

        client = QdrantClient(
            url=resolved_endpoint,
            api_key=resolved_api_key,
            prefer_grpc=False,
            timeout=resolved_timeout,
        )
        client.get_collections()
        return client, f"cluster ({resolved_endpoint})"

    client = _init_qdrant_client(
        endpoint=resolved_endpoint,
        api_key=resolved_api_key,
        local_path=resolved_local_path,
        timeout=resolved_timeout,
    )
    if resolved_endpoint and getattr(client, "_client", None) is not None:
        client_cls_name = type(getattr(client, "_client", client)).__name__
        if "Local" in client_cls_name:
            return client, f"local fallback ({resolved_local_path})"
        return client, f"cluster ({resolved_endpoint})"
    if resolved_endpoint:
        return client, f"cluster ({resolved_endpoint})"
    return client, f"local ({resolved_local_path})"


def init_qdrant_collection(
    collection_name: Optional[str] = None,
    dimension: Optional[int] = None,
    distance: Optional[str] = None,
    recreate: bool = False,
    endpoint: Optional[str] = None,
    api_key: Optional[str] = None,
    local_path: Optional[str] = None,
    no_local_fallback: bool = False,
    client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Create or verify a Qdrant collection and all 3-layer payload indexes."""
    target_col = (
        (collection_name or "").strip()
        or getattr(settings, "QDRANT_COLLECTION", "dyxi-stag")
        or "dyxi-stag"
    )
    resolved_dim = int(dimension or getattr(
        settings, "EMBEDDING_DIMENSION", 1024))
    if resolved_dim <= 0:
        raise ValueError(
            f"Vector dimension must be a positive integer, got {resolved_dim}.")
    resolved_distance = resolve_qdrant_distance(distance)

    if client is not None:
        qd_client = client
        target_location = "injected client"
    else:
        qd_client, target_location = _init_strict_qdrant_client(
            endpoint=endpoint,
            api_key=api_key,
            local_path=local_path,
            no_local_fallback=no_local_fallback,
        )

    existed_before = _qdrant_collection_exists(qd_client, target_col)
    manager = QdrantVectorStoreManager(
        collection_name=target_col,
        dimension=resolved_dim,
        client=qd_client,
        ensure_collection_exists=False,
        validate_embeddings=False,
    )

    try:
        if recreate and existed_before:
            manager.wipe_collection(
                collection_name=target_col,
                vector_size=resolved_dim,
                distance=resolved_distance,
            )
            action = "recreated"
        else:
            manager.ensure_collection(
                collection_name=target_col,
                vector_size=resolved_dim,
                distance=resolved_distance,
            )
            action = "verified" if existed_before else "created"

        verified_exists = _qdrant_collection_exists(qd_client, target_col)
        points_count = manager.get_points_count(collection_name=target_col)
        indexed_fields: List[str] = list(DEFAULT_QDRANT_PAYLOAD_INDEXES.keys())
        try:
            col_info = qd_client.get_collection(collection_name=target_col)
            payload_schema = getattr(col_info, "payload_schema", None)
            if isinstance(payload_schema, dict) and payload_schema:
                indexed_fields = list(payload_schema.keys())
        except Exception:
            pass

        return {
            "status": "success",
            "vector_db": "qdrant",
            "target": target_location,
            "collection": target_col,
            "action": action,
            "existed_before": existed_before,
            "exists": verified_exists,
            "dimension": resolved_dim,
            "distance": getattr(resolved_distance, "value", str(resolved_distance)),
            "points_count": points_count,
            "indexes_count": len(indexed_fields),
            "indexes": indexed_fields,
        }
    finally:
        manager.close()
        if client is None and hasattr(qd_client, "close"):
            try:
                qd_client.close()
            except Exception:
                pass


def init_weaviate_collection(
    collection_name: Optional[str] = None,
    dimension: Optional[int] = None,
    distance: Optional[str] = None,
    recreate: bool = False,
    url: Optional[str] = None,
    api_key: Optional[str] = None,
    http_host: Optional[str] = None,
    http_port: Optional[int] = None,
    grpc_host: Optional[str] = None,
    grpc_port: Optional[int] = None,
    client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Create or verify a Weaviate collection and its 3-layer property schema."""
    raw_col = (
        (collection_name or "").strip()
        or getattr(settings, "WEAVIATE_COLLECTION", "DyxiStag")
        or "DyxiStag"
    )
    target_col = normalize_weaviate_collection_name(raw_col)
    resolved_dim = int(dimension or getattr(
        settings, "EMBEDDING_DIMENSION", 1024))
    if resolved_dim <= 0:
        raise ValueError(
            f"Vector dimension must be a positive integer, got {resolved_dim}.")
    resolved_distance = str(
        distance or getattr(
            settings, "WEAVIATE_DISTANCE_METRIC", "cosine") or "cosine"
    ).strip()

    manager = WeaviateVectorStoreManager(
        collection_name=target_col,
        dimension=resolved_dim,
        url=url,
        api_key=api_key,
        http_host=http_host,
        http_port=http_port,
        grpc_host=grpc_host,
        grpc_port=grpc_port,
        client=client,
        ensure_collection_exists=False,
        validate_embeddings=False,
    )

    resolved_url = (url if url is not None else getattr(
        settings, "WEAVIATE_URL", "")) or ""
    if client is not None:
        target_location = "injected client"
    elif resolved_url.strip():
        target_location = f"cluster ({resolved_url.strip()})"
    else:
        host = http_host or getattr(
            settings, "WEAVIATE_HTTP_HOST", "localhost")
        port = http_port or getattr(settings, "WEAVIATE_HTTP_PORT", 8080)
        target_location = f"endpoint ({host}:{port})"

    try:
        existed_before = _weaviate_collection_exists(
            manager.client, target_col)
        if recreate and existed_before:
            manager.wipe_collection(
                collection_name=target_col,
                vector_size=resolved_dim,
                distance=resolved_distance,
            )
            action = "recreated"
        else:
            manager.ensure_collection(
                collection_name=target_col,
                vector_size=resolved_dim,
                distance=resolved_distance,
            )
            action = "verified" if existed_before else "created"

        verified_exists = _weaviate_collection_exists(
            manager.client, target_col)
        objects_count = manager.get_points_count(collection_name=target_col)
        property_names: List[str] = list(DEFAULT_WEAVIATE_PROPERTY_NAMES)
        try:
            col = manager.client.collections.get(target_col)
            cfg = col.config.get(simple=False)
            props = getattr(cfg, "properties", None) or []
            if props:
                property_names = [p.name for p in props]
        except Exception:
            pass

        return {
            "status": "success",
            "vector_db": "weaviate",
            "target": target_location,
            "collection": target_col,
            "requested_collection": raw_col,
            "action": action,
            "existed_before": existed_before,
            "exists": verified_exists,
            "dimension": resolved_dim,
            "distance": resolved_distance,
            "objects_count": objects_count,
            "properties_count": len(property_names),
            "properties": property_names,
        }
    finally:
        manager.close()


def create_vector_collection(
    provider: Optional[str] = None,
    collection_name: Optional[str] = None,
    dimension: Optional[int] = None,
    distance: Optional[str] = None,
    recreate: bool = False,
    qdrant_endpoint: Optional[str] = None,
    qdrant_api_key: Optional[str] = None,
    qdrant_local_path: Optional[str] = None,
    no_local_fallback: bool = False,
    weaviate_url: Optional[str] = None,
    weaviate_api_key: Optional[str] = None,
    weaviate_host: Optional[str] = None,
    weaviate_port: Optional[int] = None,
    weaviate_grpc_host: Optional[str] = None,
    weaviate_grpc_port: Optional[int] = None,
    client: Optional[Any] = None,
    qdrant_client: Optional[Any] = None,
    weaviate_client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Dispatch collection initialization to Qdrant, Weaviate, or both based on provider selection."""
    active_provider = normalize_provider(provider)
    if active_provider == "both":
        qdrant_res = init_qdrant_collection(
            collection_name=collection_name,
            dimension=dimension,
            distance=distance,
            recreate=recreate,
            endpoint=qdrant_endpoint,
            api_key=qdrant_api_key,
            local_path=qdrant_local_path,
            no_local_fallback=no_local_fallback,
            client=qdrant_client,
        )
        weaviate_res = init_weaviate_collection(
            collection_name=collection_name,
            dimension=dimension,
            distance=distance,
            recreate=recreate,
            url=weaviate_url,
            api_key=weaviate_api_key,
            http_host=weaviate_host,
            http_port=weaviate_port,
            grpc_host=weaviate_grpc_host,
            grpc_port=weaviate_grpc_port,
            client=weaviate_client,
        )
        return {
            "status": "success",
            "vector_db": "both",
            "qdrant": qdrant_res,
            "weaviate": weaviate_res,
        }

    if active_provider == "weaviate":
        return init_weaviate_collection(
            collection_name=collection_name,
            dimension=dimension,
            distance=distance,
            recreate=recreate,
            url=weaviate_url,
            api_key=weaviate_api_key,
            http_host=weaviate_host,
            http_port=weaviate_port,
            grpc_host=weaviate_grpc_host,
            grpc_port=weaviate_grpc_port,
            client=client or weaviate_client,
        )

    return init_qdrant_collection(
        collection_name=collection_name,
        dimension=dimension,
        distance=distance,
        recreate=recreate,
        endpoint=qdrant_endpoint,
        api_key=qdrant_api_key,
        local_path=qdrant_local_path,
        no_local_fallback=no_local_fallback,
        client=client or qdrant_client,
    )


def _print_summary(result: Dict[str, Any]) -> None:
    """Print a human-readable verification report matching scripts/init_db.py."""
    if result.get("vector_db") == "both":
        _print_summary(result["qdrant"])
        _print_summary(result["weaviate"])
        return

    provider = result["vector_db"].upper()
    count_label = "Objects" if result["vector_db"] == "weaviate" else "Points"
    count_val = result.get("objects_count", result.get("points_count", 0))
    schema_label = "Properties" if result["vector_db"] == "weaviate" else "Payload Indexes"
    schema_count = result.get(
        "properties_count", result.get("indexes_count", 0))

    print("=" * 70)
    print(f" Enterprise Agentic RAG: {provider} Collection Initialization")
    print("=" * 70)
    print(f" Vector DB:       {provider}")
    print(f" Target:          {result['target']}")
    print(f" Collection:      {result['collection']}")
    if (
        result.get("requested_collection")
        and result["requested_collection"] != result["collection"]
    ):
        print(
            f" Requested Name:  {result['requested_collection']} (normalized for Weaviate)")
    print(f" Action:          {result['action'].upper()}")
    print(f" Dimension:       {result['dimension']}")
    print(f" Distance Metric: {result['distance']}")
    print(f" {schema_label + ':':<16} {schema_count}")
    print(f" {count_label + ':':<16} {count_val}")
    print("-" * 70)
    print(
        f"[SUCCESS] {provider} collection '{result['collection']}' is ready "
        f"(exists={result['exists']})."
    )
    print("=" * 70)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for automated Qdrant / Weaviate collection creation."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)
    else:
        load_dotenv()

    parser = build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    stdout_ctx = contextlib.redirect_stdout(
        sys.stderr) if args.json_output else contextlib.nullcontext()
    try:
        with stdout_ctx:
            if args.interactive:
                args = _prompt_interactive_options(args)

            result = create_vector_collection(
                provider=args.vector_db,
                collection_name=args.collection,
                dimension=args.dimension,
                distance=args.distance,
                recreate=args.recreate,
                qdrant_endpoint=args.qdrant_endpoint,
                qdrant_api_key=args.qdrant_api_key,
                qdrant_local_path=args.qdrant_local_path,
                no_local_fallback=args.no_local_fallback,
                weaviate_url=args.weaviate_url,
                weaviate_api_key=args.weaviate_api_key,
                weaviate_host=args.weaviate_host,
                weaviate_port=args.weaviate_port,
                weaviate_grpc_host=args.weaviate_grpc_host,
                weaviate_grpc_port=args.weaviate_grpc_port,
            )
    except Exception as exc:
        if args.json_output:
            print(json.dumps({"status": "error", "error": str(exc)}, indent=2))
        else:
            print(
                f"\n[ERROR] Vector collection setup failed: {exc}", file=sys.stderr)
        return 1

    if args.json_output:
        print(json.dumps(result, indent=2))
    else:
        _print_summary(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
