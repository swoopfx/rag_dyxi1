"""Ingestion package: multimodal loading, structure-aware chunking, and database ingestion."""

from typing import Any

__all__ = [
    "ingest_file",
    "ingest_directory",
    "retrieve_similar_chunks",
    "search_structured_metadata_bm25",
    "build_augmented_llm_context",
    "wipe_all_storage",
    "wipe_qdrant_collection",
    "LangChainIngestionWorkflow",
    "MySQLMetadataManager",
    "BaseVectorStoreManager",
    "DualVectorStoreManager",
    "QdrantVectorStoreManager",
    "WeaviateVectorStoreManager",
    "TopLevelQdrantVectorStore",
    "TopLevelWeaviateVectorStore",
    "create_vector_store_manager",
    "create_vector_store",
    "get_active_vector_db_provider",
    "create_qdrant_vector_store",
    "ensure_qdrant_collection",
    "ensure_qdrant_payload_indexes",
    "create_weaviate_vector_store",
    "ensure_weaviate_collection",
    "wipe_weaviate_collection",
    "normalize_weaviate_collection_name",
    "FileIngestionSummary",
    "DirectoryIngestionSummary",
    "DocumentMetadataRecord",
    "ChunkMetadataRecord",
    "ExtractedTableRecord",
    "ExtractedImageRecord",
    "ChunkMetadataTags",
    "format_prepended_chunk_text",
    "build_structured_metadata_text",
    "extract_chunk_tags_with_llm",
    "extract_document_level_tags",
    "merge_metadata_tags",
    "batch_extract_and_prepend_chunks",
    "enrich_multimodal_element_summary",
    "build_qdrant_filter",
    "build_weaviate_filter",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        import importlib
        if name in (
            "ChunkMetadataTags",
            "format_prepended_chunk_text",
            "build_structured_metadata_text",
            "extract_chunk_tags_with_llm",
            "extract_document_level_tags",
            "merge_metadata_tags",
            "batch_extract_and_prepend_chunks",
            "enrich_multimodal_element_summary",
        ):
            module = importlib.import_module(
                "app.ingestion.metadata_optimizer")
        else:
            module = importlib.import_module("app.ingestion.processor")
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
