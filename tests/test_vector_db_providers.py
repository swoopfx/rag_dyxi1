"""Tests for separated Qdrant & Weaviate vector store classes and .env provider switching in processor.py."""

from __future__ import annotations

from pathlib import Path
import re
import sys
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
import pytest
from qdrant_client import QdrantClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.ingestion.loader.load import ExtractedTable, MultimodalDocument
from app.ingestion.processor import (
    BaseVectorStoreManager,
    LangChainIngestionWorkflow,
    MySQLMetadataManager,
    QdrantVectorStoreManager,
    TopLevelWeaviateVectorStore,
    WeaviateVectorStoreManager,
    build_cli_parser,
    build_weaviate_filter,
    create_vector_store_manager,
    get_active_vector_db_provider,
    normalize_weaviate_collection_name,
    retrieve_similar_chunks,
    search_structured_metadata_bm25,
    wipe_all_storage,
)
from app.ingestion.vector_stores import (
    CANONICAL_VECTOR_PAYLOAD_FIELDS,
    DEFAULT_QDRANT_PAYLOAD_INDEXES,
    DEFAULT_WEAVIATE_PROPERTIES,
    DEFAULT_WEAVIATE_PROPERTY_NAMES,
    UNINDEXED_VECTOR_PAYLOAD_FIELDS,
)


class _FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[0.5, 0.5, 0.5, 0.5] for _ in texts]

    def embed_query(self, text):
        return [0.5, 0.5, 0.5, 0.5]


class _InMemoryWeaviateBatch:
    def __init__(self, client: "_InMemoryWeaviateClient"):
        self._client = client

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def add_object(self, *, collection, properties, uuid, vector=None, tenant=None):
        col = self._client._store[collection]
        col["objects"][str(uuid)] = {
            "uuid": str(uuid),
            "properties": dict(properties),
            "vector": list(vector) if vector is not None else None,
        }


class _InMemoryWeaviateBatchManager:
    def __init__(self, client: "_InMemoryWeaviateClient"):
        self._client = client
        self.failed_objects = []

    def dynamic(self):
        return _InMemoryWeaviateBatch(self._client)

    def fixed_size(self, batch_size: int = 100):
        return _InMemoryWeaviateBatch(self._client)


class _InMemoryWeaviateQuery:
    def __init__(self, col_data: dict):
        self._col_data = col_data

    @staticmethod
    def _matches_filter(props: dict, flt) -> bool:
        if flt is None:
            return True
        if hasattr(flt, "filters"):
            # _FilterAnd / _FilterOr
            cls_name = type(flt).__name__
            sub_results = [_InMemoryWeaviateQuery._matches_filter(props, sub) for sub in flt.filters]
            if "Or" in cls_name:
                return any(sub_results)
            return all(sub_results)
        target = getattr(flt, "target", None)
        val = getattr(flt, "value", None)
        op = getattr(flt, "operator", None)
        op_name = getattr(op, "name", str(op)).upper() if op is not None else ""
        prop_val = props.get(target)
        if "CONTAINS_ANY" in op_name:
            if isinstance(prop_val, list):
                return any(item in prop_val for item in (val or []))
            return prop_val in (val or [])
        if "CONTAINS_ALL" in op_name:
            if isinstance(prop_val, list):
                return all(item in prop_val for item in (val or []))
            return False
        if "EQUAL" in op_name and "NOT" not in op_name:
            return prop_val == val
        if "NOT_EQUAL" in op_name:
            return prop_val != val
        return True

    def near_vector(self, near_vector, limit=5, filters=None, **kwargs):
        objs = []
        for obj in self._col_data["objects"].values():
            if not self._matches_filter(obj["properties"], filters):
                continue
            objs.append(
                SimpleNamespace(
                    uuid=obj["uuid"],
                    properties=dict(obj["properties"]),
                    vector={"default": obj["vector"]} if obj["vector"] else None,
                    metadata=SimpleNamespace(certainty=0.95, distance=0.05, score=None),
                )
            )
        return SimpleNamespace(objects=objs[:limit])

    def hybrid(self, query=None, vector=None, alpha=0.5, limit=5, filters=None, **kwargs):
        objs = []
        for obj in self._col_data["objects"].values():
            if not self._matches_filter(obj["properties"], filters):
                continue
            objs.append(
                SimpleNamespace(
                    uuid=obj["uuid"],
                    properties=dict(obj["properties"]),
                    vector={"default": obj["vector"]} if obj["vector"] else None,
                    metadata=SimpleNamespace(score=0.91, certainty=None, distance=None),
                )
            )
        return SimpleNamespace(objects=objs[:limit])

    def bm25(self, query, query_properties=None, limit=5, filters=None, **kwargs):
        q_tokens = set(re.findall(r"[a-z0-9]+", (query or "").lower()))
        props_to_check = query_properties or ["structured_metadata_text"]
        scored = []
        for obj in self._col_data["objects"].values():
            if not self._matches_filter(obj["properties"], filters):
                continue
            haystack = " ".join(str(obj["properties"].get(p) or "") for p in props_to_check).lower()
            h_tokens = re.findall(r"[a-z0-9]+", haystack)
            overlap = sum(h_tokens.count(t) for t in q_tokens)
            if overlap > 0:
                scored.append(
                    SimpleNamespace(
                        uuid=obj["uuid"],
                        properties=dict(obj["properties"]),
                        metadata=SimpleNamespace(score=float(overlap)),
                    )
                )
        scored.sort(key=lambda o: o.metadata.score, reverse=True)
        return SimpleNamespace(objects=scored[:limit])


class _InMemoryWeaviateCollection:
    def __init__(self, name: str, col_data: dict):
        self.name = name
        self._col_data = col_data
        self.query = _InMemoryWeaviateQuery(col_data)
        self.config = SimpleNamespace(
            get=lambda simple=False: SimpleNamespace(
                multi_tenancy_config=SimpleNamespace(enabled=False),
                properties=col_data["properties"],
            ),
            add_property=lambda prop: col_data["properties"].append(prop),
        )
        self.aggregate = SimpleNamespace(
            over_all=lambda total_count=True, **kwargs: SimpleNamespace(
                total_count=len(col_data["objects"])
            )
        )


class _InMemoryWeaviateCollections:
    def __init__(self, store: dict):
        self._store = store

    def exists(self, name: str) -> bool:
        return name in self._store

    def create(self, name: str, properties=None, vector_config=None, inverted_index_config=None, **kwargs):
        self._store[name] = {
            "properties": list(properties or []),
            "vector_config": vector_config,
            "inverted_index_config": inverted_index_config,
            "objects": {},
        }
        return self.get(name)

    def create_from_dict(self, schema: dict):
        name = schema["class"]
        return self.create(name=name, properties=[])

    def get(self, name: str) -> _InMemoryWeaviateCollection:
        return _InMemoryWeaviateCollection(name, self._store[name])

    def delete(self, name: str):
        self._store.pop(name, None)


class _InMemoryWeaviateClient:
    def __init__(self):
        self._store = {}
        self.collections = _InMemoryWeaviateCollections(self._store)
        self.batch = _InMemoryWeaviateBatchManager(self)
        self.integrations = SimpleNamespace(configure=lambda *a, **kw: None)
        self.closed = False

    def close(self):
        self.closed = True


def test_env_declares_vector_db_provider_and_weaviate_settings():
    """Verify .env and app/config.py declare VECTOR_DB_PROVIDER and Weaviate settings."""
    env_keys = {}
    for line in Path(".env").read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k, v = stripped.split("=", 1)
            env_keys[k.strip()] = v.strip()

    assert "VECTOR_DB_PROVIDER" in env_keys
    assert env_keys["VECTOR_DB_PROVIDER"].lower() in ("qdrant", "weaviate", "both")
    for wkey in (
        "WEAVIATE_URL",
        "WEAVIATE_API_KEY",
        "WEAVIATE_COLLECTION",
        "WEAVIATE_HTTP_HOST",
        "WEAVIATE_HTTP_PORT",
        "WEAVIATE_GRPC_PORT",
        "WEAVIATE_DISTANCE_METRIC",
    ):
        assert wkey in env_keys, f"Expected '{wkey}' in .env"

    assert hasattr(settings, "VECTOR_DB_PROVIDER")
    assert bool(settings.WEAVIATE_COLLECTION)
    normalized_col = normalize_weaviate_collection_name(settings.WEAVIATE_COLLECTION)
    assert re.match(r"^[A-Z][_0-9A-Za-z]*$", normalized_col)
    assert settings.WEAVIATE_HTTP_PORT == 8080
    assert settings.WEAVIATE_GRPC_PORT == 50051


def test_provider_selection_from_env_and_settings(monkeypatch):
    """Verify VECTOR_DB_PROVIDER controls which manager create_vector_store_manager selects."""
    monkeypatch.setattr(settings, "VECTOR_DB_PROVIDER", "qdrant")
    assert get_active_vector_db_provider() == "qdrant"

    monkeypatch.setattr(settings, "VECTOR_DB_PROVIDER", "weaviate")
    assert get_active_vector_db_provider() == "weaviate"

    # Also test os.environ override when settings attribute wasn't manually mutated
    monkeypatch.setattr(settings, "VECTOR_DB_PROVIDER", settings._INITIAL_VECTOR_DB_PROVIDER)
    monkeypatch.setenv("VECTOR_DB_PROVIDER", "weaviate")
    assert get_active_vector_db_provider() == "weaviate"

    with pytest.raises(ValueError, match="Unsupported VECTOR_DB_PROVIDER"):
        get_active_vector_db_provider("pinecone")

    qd_mgr = create_vector_store_manager(
        provider="qdrant",
        collection_name="test_sel_q",
        client=QdrantClient(":memory:"),
        embedding=_FakeEmbeddings(),
        dimension=4,
    )
    assert isinstance(qd_mgr, QdrantVectorStoreManager)
    assert isinstance(qd_mgr, BaseVectorStoreManager)
    assert qd_mgr.provider_name == "qdrant"

    wv_client = _InMemoryWeaviateClient()
    wv_mgr = create_vector_store_manager(
        provider="weaviate",
        collection_name="test_sel_w",
        client=wv_client,
        embedding=_FakeEmbeddings(),
        dimension=4,
    )
    assert isinstance(wv_mgr, WeaviateVectorStoreManager)
    assert isinstance(wv_mgr, BaseVectorStoreManager)
    assert wv_mgr.provider_name == "weaviate"
    assert wv_mgr.collection_name == "Test_sel_w"


def test_qdrant_manager_separated_functionality():
    """Verify QdrantVectorStoreManager exposes full Qdrant CRUD, filtering, BM25, and wipe."""
    mgr = QdrantVectorStoreManager(
        collection_name="qdrant_unit_col",
        client=QdrantClient(":memory:"),
        embedding=_FakeEmbeddings(),
        dimension=4,
    )
    assert mgr.provider_name == "qdrant"
    assert mgr.collection_name == "qdrant_unit_col"
    assert "neurotypes" in mgr.ensure_indexes()

    doc = Document(
        page_content="[Semantic Context | Headings: Sensory Play]\n\nTactile choice supports regulation.",
        metadata={
            "content_type": "text",
            "chunk_id": "guide.md#chunk_00000",
            "document_id": "doc-1",
            "neurotypes": ["Autism"],
            "age_band": "2-6",
            "is_deprecated": False,
            "structured_metadata_text": "Autism 2-6 Tactile Processing NAEYC",
            "raw_text": "Tactile choice supports regulation.",
        },
    )
    ids = mgr.add_documents([doc], ids=["00000000-0000-5000-8000-000000000001"])
    assert len(ids) == 1
    assert mgr.get_points_count() == 1

    hits = mgr.similarity_search("tactile regulation", top_k=2, metadata_filters={"neurotype": "Autism"})
    assert len(hits) == 1
    assert hits[0][0].metadata["chunk_id"] == "guide.md#chunk_00000"

    bm25_hits = mgr.bm25_search("NAEYC Autism", top_k=2, exclude_deprecated=True)
    assert len(bm25_hits) == 1

    assert mgr.wipe_collection() is True
    assert mgr.get_points_count() == 0


def test_weaviate_schema_filtering_and_normalization():
    """Verify Weaviate collection naming, 3-layer schema creation, and Filter construction."""
    assert normalize_weaviate_collection_name("dyxi_stag") == "Dyxi_stag"
    assert normalize_weaviate_collection_name("my-index.v2") == "My_index_v2"
    assert normalize_weaviate_collection_name("123test") == "C_123test"

    client = _InMemoryWeaviateClient()
    mgr = WeaviateVectorStoreManager(
        collection_name="neuro_col",
        client=client,
        embedding=_FakeEmbeddings(),
        dimension=4,
    )
    assert mgr.collection_name == "Neuro_col"
    created_props = {p.name for p in client._store["Neuro_col"]["properties"]}
    assert set(DEFAULT_WEAVIATE_PROPERTY_NAMES) <= created_props
    for expected in (
        "content_type",
        "summary",
        "structured_metadata_text",
        "prepended_metadata_header",
        "age_band",
        "neurotypes",
        "cognitive_domains",
        "support_focus",
        "audience",
        "doc_type",
        "category",
        "is_deprecated",
        "document_id",
        "chunk_id",
        "table_id",
        "image_id",
        "formula_id",
        "entities",
        "evidence_source",
        "section_path",
        "prev_chunk_id",
        "next_chunk_id",
        "parent_chunk_id",
        "related_chunk_ids",
        "docling_self_refs",
        "docling_parent_refs",
        "docling_child_refs",
        "docling_labels",
        "raw_text",
    ):
        assert expected in created_props

    wf = build_weaviate_filter(
        metadata_filters={
            "neurotype": "Autism",
            "cognitive_domains": ["Tactile Processing", "Working Memory"],
            "age_band": "2-6",
            "page_numbers": {"gte": 1, "lte": 5},
        },
        category="Sensory Regulation",
        exclude_deprecated=True,
        entity="NAEYC",
    )
    assert wf is not None
    assert len(wf.filters) == 8  # neurotypes, cognitive_domains, age_band, page>=1, page<=5, is_deprecated, category, entities


def test_processor_uses_weaviate_when_env_provider_is_weaviate(tmp_path, monkeypatch):
    """Verify processor.py workflow, retrieval, BM25, and wipe select Weaviate from VECTOR_DB_PROVIDER."""
    monkeypatch.setattr(settings, "VECTOR_DB_PROVIDER", "weaviate")

    fake_weaviate_client = _InMemoryWeaviateClient()
    db_path = tmp_path / "weaviate_processor_test.db"
    mysql_mgr = MySQLMetadataManager(database_url=f"sqlite:///{db_path}")

    with patch(
        "app.ingestion.vector_stores.weaviate_store._init_weaviate_client",
        return_value=fake_weaviate_client,
    ):
        workflow = LangChainIngestionWorkflow(
            mysql_manager=mysql_mgr,
            collection_name="neuro_weaviate_test",
            dimension=4,
            enable_metadata_prepending=True,
            enable_llm_tagging=False,
        )
        # Override embeddings adapter on manager so no live Gemini key is needed in unit test
        workflow.vector_store_manager._active_embedding = _FakeEmbeddings()
        workflow.vector_store_manager.vector_store._embedding = _FakeEmbeddings()

        assert workflow.vector_db_provider == "weaviate"
        assert isinstance(workflow.vector_store_manager, WeaviateVectorStoreManager)
        assert isinstance(workflow.vector_store, TopLevelWeaviateVectorStore)
        assert workflow.collection_name == "Neuro_weaviate_test"

        doc_autism = MultimodalDocument(
            file_path=str(tmp_path / "Autism_ADHD_Sensory_2_6.md"),
            file_name="Autism_ADHD_Sensory_2_6.md",
            file_extension=".md",
            plain_text=(
                "Caregiver guide from NAEYC for autistic and ADHD children ages 2-6: "
                "sensory-friendly tactile process art supports emotional regulation and working memory."
            ),
            tables=[
                ExtractedTable(
                    index=0,
                    markdown="| Activity | Support |\n|---|---|\n| Clay | Choice board |",
                    data_rows=[["Activity", "Support"], ["Clay", "Choice board"]],
                    num_rows=1,
                    num_cols=2,
                    caption="Sensory Clay Options",
                    page_no=1,
                )
            ],
        )
        doc_dyslexia = MultimodalDocument(
            file_path=str(tmp_path / "Dyslexia_6_12.md"),
            file_name="Dyslexia_6_12.md",
            file_extension=".md",
            plain_text="Educator guide for dyslexic students ages 6-12 focusing on phonological awareness.",
        )

        for d in (doc_autism, doc_dyslexia):
            s0 = {"document": d, "file_path": d.file_path, "start_time": 0.0}
            s1 = workflow._chunk_step(s0)
            s2 = workflow._prepare_documents_step(s1)
            summary = workflow._store_step(s2)
            assert summary.vector_db == "weaviate"

        assert workflow.vector_store_manager.get_points_count() == 3

        # Dense semantic retrieval via processor.retrieve_similar_chunks (automatically picks Weaviate)
        hits = retrieve_similar_chunks(
            query="sensory-friendly process art",
            top_k=5,
            collection_name="neuro_weaviate_test",
            mysql_manager=mysql_mgr,
            vector_store_manager=workflow.vector_store_manager,
            metadata_filters={"neurotype": "ADHD", "cognitive_domain": "Working Memory", "age_band": "2-6"},
        )
        assert len(hits) == 2
        assert all("ADHD" in h["neurotypes"] and "Working Memory" in h["cognitive_domains"] for h in hits)
        assert any(h["content_type"] == "table_summary" and "intact_table_markdown" in h for h in hits)

        # Native BM25 retrieval via processor.search_structured_metadata_bm25
        bm25_hits = search_structured_metadata_bm25(
            query="NAEYC ADHD Working Memory",
            top_k=5,
            collection_name="neuro_weaviate_test",
            mysql_manager=mysql_mgr,
            vector_store_manager=workflow.vector_store_manager,
            exclude_deprecated=True,
        )
        assert len(bm25_hits) >= 1
        assert bm25_hits[0]["score"] > 0
        assert "ADHD" in bm25_hits[0]["neurotypes"]

        # Full storage wipe selects Weaviate automatically via VECTOR_DB_PROVIDER
        wipe_res = wipe_all_storage(
            collection_name="neuro_weaviate_test",
            mysql_manager=mysql_mgr,
        )
        assert wipe_res["vector_db_provider"] == "weaviate"
        assert wipe_res["weaviate_collection_wiped"] == "Neuro_weaviate_test"
        assert wipe_res["weaviate_objects_remaining"] == 0


def test_cli_vector_db_flag():
    """Verify CLI parser exposes --vector-db override and vector-agnostic wipe flags."""
    parser = build_cli_parser()
    args = parser.parse_args(["--vector-db", "weaviate", "--wipe-weaviate-only", "-c", "DyxiStag"])
    assert args.vector_db == "weaviate"
    assert args.wipe_qdrant_only is True
    assert args.collection == "DyxiStag"


def test_chunker_weaviate_methods_and_payload_sanitization():
    """Verify ProcessedChunk Weaviate property/object builders and chunk_text consistency."""
    from app.ingestion.chunking.chunker import ChunkMetadata, ProcessedChunk, chunk_text

    chunks = chunk_text(
        "NAEYC supports tactile process art for autistic children aged 2-6.\n\n"
        "Co-regulation prompts lower transitions demand for ADHD learners.",
        max_tokens=20,
        source_file="Sensory_Guide.md",
    )
    assert len(chunks) >= 2

    chunk = ProcessedChunk(
        chunk_id="Sensory_Guide.md#chunk_00000",
        index=0,
        text="Choice-driven clay play supports regulation.",
        contextualized_text="Sensory Play\nChoice-driven clay play supports regulation.",
        prepended_text="[Semantic Context | Headings: Sensory Play]\n\nSensory Play\nChoice-driven clay play supports regulation.",
        metadata=ChunkMetadata(
            source_file="Sensory_Guide.md",
            page_numbers=[1],
            neurotypes=["Autism"],
            cognitive_domains=["Tactile Processing"],
            age_band=None,  # Should be stripped in Weaviate properties
            is_deprecated=False,
        ),
    )

    vec_payload = chunk.to_vector_payload(document_id="doc-w-1")
    assert vec_payload == chunk.to_qdrant_payload(document_id="doc-w-1")
    assert "age_band" not in vec_payload  # None stripped identically across Qdrant and Weaviate

    vec_payload_with_none = chunk.to_vector_payload(document_id="doc-w-1", drop_none=False)
    assert "age_band" in vec_payload_with_none and vec_payload_with_none["age_band"] is None

    wv_props = chunk.to_weaviate_properties(document_id="doc-w-1")
    assert wv_props == chunk.to_weaviate_payload(document_id="doc-w-1")
    assert wv_props == chunk.to_qdrant_payload(document_id="doc-w-1", include_embedding_text=True)
    assert "age_band" not in wv_props  # None stripped for typed Weaviate properties
    assert wv_props["is_deprecated"] is False  # Booleans preserved
    assert wv_props["page_content"] == chunk.embedding_text
    assert wv_props["raw_text"] == chunk.text
    assert wv_props["neurotypes"] == ["Autism"]

    wv_props_no_text = chunk.to_weaviate_properties(
        document_id="doc-w-1", include_embedding_text=False
    )
    assert "page_content" not in wv_props_no_text
    assert wv_props_no_text == vec_payload

    wv_obj = chunk.to_weaviate_object(document_id="doc-w-1")
    assert len(wv_obj["uuid"]) == 36
    assert wv_obj["text_to_embed"] == chunk.embedding_text
    assert wv_obj["properties"]["chunk_id"] == chunk.chunk_id


def test_qdrant_and_weaviate_canonical_46_field_schema_parity():
    """Verify Qdrant indexes + unindexed fields match Weaviate properties and CANONICAL_VECTOR_PAYLOAD_FIELDS 1-to-1."""
    qdrant_indexed = set(DEFAULT_QDRANT_PAYLOAD_INDEXES.keys())
    weaviate_props = set(DEFAULT_WEAVIATE_PROPERTY_NAMES)

    assert len(CANONICAL_VECTOR_PAYLOAD_FIELDS) == 46
    assert len(DEFAULT_WEAVIATE_PROPERTIES) == 46
    assert len(qdrant_indexed) == 44
    assert UNINDEXED_VECTOR_PAYLOAD_FIELDS == {"raw_text", "base64_uri"}
    assert qdrant_indexed.isdisjoint(UNINDEXED_VECTOR_PAYLOAD_FIELDS)
    assert qdrant_indexed | UNINDEXED_VECTOR_PAYLOAD_FIELDS == weaviate_props
    assert weaviate_props == CANONICAL_VECTOR_PAYLOAD_FIELDS

    # Weaviate only allows index_range_filters=True on scalar INT, NUMBER, or DATE properties
    from weaviate.classes.config import DataType
    range_allowed_types = {DataType.INT, DataType.NUMBER, DataType.DATE}
    for prop in DEFAULT_WEAVIATE_PROPERTIES:
        if getattr(prop, "index_range_filters", False):
            assert prop.data_type in range_allowed_types, (
                f"Property '{prop.name}' ({prop.data_type}) cannot set index_range_filters=True in Weaviate"
            )

    # Verify ensure_weaviate_collection falls back to HFresh when a cluster rejects HNSW
    from app.ingestion.vector_stores.weaviate_store import ensure_weaviate_collection
    hfresh_client = _InMemoryWeaviateClient()
    orig_create = hfresh_client.collections.create
    attempts = []

    def _reject_hnsw_then_accept(name, **kwargs):
        vec_cfg = kwargs.get("vector_config")
        idx_cfg = getattr(vec_cfg, "vectorIndexConfig", None) or getattr(vec_cfg, "vector_index_config", None)
        attempts.append(type(idx_cfg).__name__)
        if len(attempts) == 1:
            raise RuntimeError("hnsw is not allowed for vector_index_type. Allowed values: hfresh.")
        return orig_create(name=name, **kwargs)

    hfresh_client.collections.create = _reject_hnsw_then_accept
    created_name = ensure_weaviate_collection(hfresh_client, collection_name="dyxi-stag")
    assert created_name == "Dyxi_stag"
    assert hfresh_client.collections.exists("Dyxi_stag")
    assert len(attempts) == 2
    assert "HFresh" in attempts[1]

    # Verify previously mismatched and live dyxi-stag fields are all covered
    for required_indexed in (
        "page_content",
        "table_summary",
        "image_summary",
        "source_folder",
        "docling_child_refs",
        "caption",
        "num_rows",
        "num_cols",
        "description",
        "label",
        "saved_path",
        "latex",
        "context",
        "model_used",
        "timestamp",
    ):
        assert required_indexed in qdrant_indexed
        assert required_indexed in weaviate_props


def test_qdrant_and_weaviate_end_to_end_stored_payload_and_read_parity(tmp_path):
    """Verify Qdrant and Weaviate store identical flat 46-field payloads (no None, authoritative page_content) and return identical read shapes."""
    from app.ingestion.loader.load import ExtractedFormula, ExtractedImage

    source_dir = tmp_path / "true_data"
    source_dir.mkdir(parents=True, exist_ok=True)
    source_file = str(source_dir / "Autism_Sensory_Guide.md")

    doc = MultimodalDocument(
        file_path=source_file,
        file_name="Autism_Sensory_Guide.md",
        file_extension=".md",
        plain_text=(
            "Caregiver guide from NAEYC for autistic children ages 2-6: "
            "sensory-friendly tactile process art supports emotional regulation."
        ),
        tables=[
            ExtractedTable(
                index=0,
                markdown="| Activity | Support |\n|---|---|\n| Clay | Choice board |",
                data_rows=[["Activity", "Support"], ["Clay", "Choice board"]],
                num_rows=1,
                num_cols=2,
                caption="Sensory Clay Options",
                page_no=1,
            )
        ],
        images=[
            ExtractedImage(
                index=0,
                caption="Calm Corner Visual",
                description="Diagram of a low-stimulation calm corner.",
                label="diagram",
                saved_path="/tmp/calm.png",
                base64_uri="data:image/png;base64,iVBORw0KGgo=",
                page_no=1,
            )
        ],
        formulas=[
            ExtractedFormula(
                index=0,
                latex=r"\text{ZPD} = A - I",
                context="Scaffolding gap",
                page_no=1,
            )
        ],
    )

    qd_client = QdrantClient(":memory:")
    qd_mgr = QdrantVectorStoreManager(
        collection_name="parity_col",
        client=qd_client,
        embedding=_FakeEmbeddings(),
        dimension=4,
    )
    wv_client = _InMemoryWeaviateClient()
    wv_mgr = WeaviateVectorStoreManager(
        collection_name="parity_col",
        client=wv_client,
        embedding=_FakeEmbeddings(),
        dimension=4,
    )

    mysql_q = MySQLMetadataManager(database_url=f"sqlite:///{tmp_path / 'q.db'}")
    mysql_w = MySQLMetadataManager(database_url=f"sqlite:///{tmp_path / 'w.db'}")

    for mgr, db_mgr in ((qd_mgr, mysql_q), (wv_mgr, mysql_w)):
        wf = LangChainIngestionWorkflow(
            mysql_manager=db_mgr,
            vector_store_manager=mgr,
            dimension=4,
            enable_metadata_prepending=True,
            enable_llm_tagging=False,
        )
        s0 = {"document": doc, "file_path": source_file, "start_time": 0.0}
        s1 = wf._chunk_step(s0)
        s2 = wf._prepare_documents_step(s1)
        wf._store_step(s2)

    qd_records, _ = qd_client.scroll("parity_col", limit=20, with_payload=True, with_vectors=False)
    qd_by_type = {r.payload["content_type"]: dict(r.payload) for r in qd_records}
    wv_by_type = {
        obj["properties"]["content_type"]: dict(obj["properties"])
        for obj in wv_client._store["Parity_col"]["objects"].values()
    }

    assert set(qd_by_type.keys()) == {"text", "table_summary", "image_summary", "formula_summary"}
    assert set(wv_by_type.keys()) == set(qd_by_type.keys())

    for ctype in ("text", "table_summary", "image_summary", "formula_summary"):
        q_payload = qd_by_type[ctype]
        w_payload = wv_by_type[ctype]
        # Exact key parity and strict canonical 46-field compliance
        assert set(q_payload.keys()) == set(w_payload.keys()), f"Key mismatch for {ctype}"
        assert set(q_payload.keys()) <= CANONICAL_VECTOR_PAYLOAD_FIELDS
        # No None values stored in either backend
        assert all(v is not None for v in q_payload.values())
        assert all(v is not None for v in w_payload.values())
        # Identical values (except timestamp which differs by milliseconds)
        for key in q_payload:
            if key == "timestamp":
                assert isinstance(q_payload[key], str) and isinstance(w_payload[key], str)
            else:
                assert q_payload[key] == w_payload[key], f"Value mismatch for {ctype}.{key}"
        assert q_payload["source_folder"] == "true_data"

    assert "table_summary" in qd_by_type["table_summary"]
    assert "image_summary" in qd_by_type["image_summary"]
    assert qd_by_type["image_summary"]["base64_uri"] == "data:image/png;base64,iVBORw0KGgo="

    # Verify read-path parity: page_content is popped from Document.metadata on BOTH backends
    qd_docs = qd_mgr.similarity_search("sensory", top_k=4)
    wv_docs = wv_mgr.similarity_search("sensory", top_k=4)
    assert len(qd_docs) == 4 and len(wv_docs) == 4
    for d, _ in qd_docs:
        assert "page_content" not in d.metadata
        assert d.page_content
    for d, _ in wv_docs:
        assert "page_content" not in d.metadata
        assert d.page_content

    # Verify hydration returns docling_child_refs, timestamp, source_folder, table_summary, image_summary
    qd_hits = retrieve_similar_chunks("sensory", top_k=4, vector_store_manager=qd_mgr, mysql_manager=mysql_q)
    wv_hits = retrieve_similar_chunks("sensory", top_k=4, vector_store_manager=wv_mgr, mysql_manager=mysql_w)
    for hits in (qd_hits, wv_hits):
        assert len(hits) == 4
        for h in hits:
            assert h["source_folder"] == "true_data"
            assert h["timestamp"] is not None
            assert isinstance(h["docling_child_refs"], list)
        tbl_hit = next(h for h in hits if h["content_type"] == "table_summary")
        assert tbl_hit["table_summary"]
        img_hit = next(h for h in hits if h["content_type"] == "image_summary")
        assert img_hit["image_summary"]
        assert img_hit["base64_uri"] == "data:image/png;base64,iVBORw0KGgo="


def test_processor_targets_both_qdrant_and_weaviate_with_folder_and_image_base64(tmp_path, monkeypatch):
    """Verify processor targets BOTH Qdrant & Weaviate, differentiates chunks by source_folder, and embeds base64_uri."""
    from PIL import Image
    from app.ingestion.loader.load import ExtractedImage
    from app.ingestion.processor import DualVectorStoreManager

    monkeypatch.setattr(settings, "VECTOR_DB_PROVIDER", "both")
    assert get_active_vector_db_provider() == "both"

    game_dir = tmp_path / "game"
    game_dir.mkdir(parents=True, exist_ok=True)
    doc_path = game_dir / "Sensory_Game_Guide.md"
    doc_path.write_text("Cooperative sensory game rules for ages 2-6.", encoding="utf-8")

    pil_img = Image.new("RGB", (24, 24), color=(15, 180, 90))
    doc_game = MultimodalDocument(
        file_path=str(doc_path),
        file_name="Sensory_Game_Guide.md",
        file_extension=".md",
        plain_text="Cooperative sensory game rules for autistic children ages 2-6.",
        images=[
            ExtractedImage(
                index=0,
                caption="Game Turn Card",
                description="Visual turn-taking card for sensory play.",
                label="picture",
                page_no=1,
                image=pil_img,
            )
        ],
    )

    qdrant_client = QdrantClient(":memory:")
    weaviate_client = _InMemoryWeaviateClient()
    db_path = tmp_path / "dual_processor_test.db"
    mysql_mgr = MySQLMetadataManager(database_url=f"sqlite:///{db_path}")

    with patch(
        "app.ingestion.vector_stores.qdrant_store._init_qdrant_client",
        return_value=qdrant_client,
    ), patch(
        "app.ingestion.vector_stores.weaviate_store._init_weaviate_client",
        return_value=weaviate_client,
    ):
        workflow = LangChainIngestionWorkflow(
            mysql_manager=mysql_mgr,
            collection_name="dual_neuro_test",
            dimension=4,
            enable_metadata_prepending=True,
            enable_llm_tagging=False,
        )
        assert workflow.vector_db_provider == "both"
        assert isinstance(workflow.vector_store_manager, DualVectorStoreManager)

        fake_emb = _FakeEmbeddings()
        workflow.vector_store_manager._active_embedding = fake_emb
        workflow.vector_store_manager.qdrant_manager._vector_store._embeddings = fake_emb
        workflow.vector_store_manager.weaviate_manager._active_embedding = fake_emb
        workflow.vector_store_manager.weaviate_manager._vector_store._embedding = fake_emb

        s0 = {"document": doc_game, "file_path": str(doc_path), "start_time": 0.0}
        s1 = workflow._chunk_step(s0)
        s2 = workflow._prepare_documents_step(s1)
        summary = workflow._store_step(s2)

        assert summary.vector_db == "both"
        counts = workflow.vector_store_manager.get_points_counts()
        assert counts["qdrant"] == 2
        assert counts["weaviate"] == 2

        qd_points, _ = qdrant_client.scroll(collection_name="dual_neuro_test", with_payload=True)
        assert len(qd_points) == 2
        for pt in qd_points:
            assert pt.payload["source_folder"] == "game"
            assert "game" in pt.payload["structured_metadata_text"].lower()
            assert all(v is not None for v in pt.payload.values())
        qd_img_pts = [p for p in qd_points if p.payload.get("content_type") == "image_summary"]
        assert len(qd_img_pts) == 1
        assert str(qd_img_pts[0].payload.get("base64_uri", "")).startswith("data:image/png;base64,")
        assert qd_img_pts[0].payload.get("image_summary")
        assert "table_summary" not in qd_img_pts[0].payload

        wv_objs = list(weaviate_client._store["Dual_neuro_test"]["objects"].values())
        assert len(wv_objs) == 2
        for obj in wv_objs:
            assert obj["properties"]["source_folder"] == "game"
            assert "game" in obj["properties"]["structured_metadata_text"].lower()
            assert all(v is not None for v in obj["properties"].values())
        wv_img_objs = [o for o in wv_objs if o["properties"].get("content_type") == "image_summary"]
        assert len(wv_img_objs) == 1
        assert str(wv_img_objs[0]["properties"].get("base64_uri", "")).startswith("data:image/png;base64,")
        assert wv_img_objs[0]["properties"].get("image_summary")
        assert "table_summary" not in wv_img_objs[0]["properties"]

        mysql_rows = mysql_mgr.query_chunks_by_metadata(source_folder="game")
        assert len(mysql_rows) == 1
        assert mysql_rows[0]["source_folder"] == "game"

        qd_hits = workflow.vector_store_manager.qdrant_manager.similarity_search(
            "sensory game", top_k=5, metadata_filters={"source_folder": "game"}
        )
        wv_hits = workflow.vector_store_manager.weaviate_manager.similarity_search(
            "sensory game", top_k=5, metadata_filters={"source_folder": "game"}
        )
        assert len(qd_hits) == 2
        assert len(wv_hits) == 2

        wipe_res = wipe_all_storage(
            collection_name="dual_neuro_test",
            mysql_manager=mysql_mgr,
            vector_store_manager=workflow.vector_store_manager,
        )
        assert wipe_res["vector_db_provider"] == "both"
        assert wipe_res["qdrant_points_remaining"] == 0
        assert wipe_res["weaviate_objects_remaining"] == 0
