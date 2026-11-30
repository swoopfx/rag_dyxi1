"""Tests for Neurodivergent Education & Developmental Neuroscience 3-Layer Metadata Optimization, Separation, and Hard Filtering."""

from pathlib import Path
import sys
from unittest.mock import MagicMock, patch

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion.metadata_optimizer import (
    ChunkMetadataTags,
    _LLMChunkMetadataExtraction,
    _fallback_heuristic_tags,
    batch_extract_and_prepend_chunks,
    extract_chunk_tags_with_llm,
    format_prepended_chunk_text,
)
from app.ingestion.chunking.chunker import ChunkMetadata, ProcessedChunk, chunk_document


def test_chunk_metadata_tags_pydantic_schema():
    """Verify ChunkMetadataTags supports Layer 1/2/3 fields with singular alias coercion."""
    tags_default = ChunkMetadataTags()
    assert tags_default.category == "General"
    assert tags_default.domain_terminology == []
    assert tags_default.neurotypes == []
    assert tags_default.neurotype is None
    assert tags_default.cognitive_domains == []
    assert tags_default.cognitive_domain is None
    assert tags_default.age_band is None
    assert tags_default.entities == []
    assert tags_default.evidence_source is None
    assert tags_default.is_deprecated is False
    assert tags_default.summary is None

    tags_custom = ChunkMetadataTags(
        domain_terminology=["Tactile Defensiveness", "Sensory Modulation", "Zone of Proximal Development"],
        summary="Open-ended tactile process art supports sensory exploration and regulation.",
        neurotypes=["Autism", "ADHD", "Autism"],
        age_band="ages 2-6",
        cognitive_domains=["Tactile Processing", "Emotional Regulation", "Executive Function"],
        support_focus="Process Art",
        audience="Caregiver",
        doc_type="Activity Framework",
        category="Sensory Regulation",
        entities=["NAEYC", "Vygotsky", "ZPD"],
        evidence_source="NAEYC",
        is_deprecated=False,
    ).normalize()

    assert tags_custom.domain_terminology == [
        "Tactile Defensiveness",
        "Sensory Modulation",
        "Zone of Proximal Development",
    ]
    assert tags_custom.neurotypes == ["Autism", "ADHD"]
    assert tags_custom.neurotype == "Autism"
    assert tags_custom.age_band == "2-6"
    assert tags_custom.cognitive_domains == ["Tactile Processing", "Emotional Regulation", "Executive Function"]
    assert tags_custom.cognitive_domain == "Tactile Processing"
    assert tags_custom.support_focus == "Process Art"
    assert tags_custom.audience == "Caregiver"
    assert tags_custom.doc_type == "Activity Framework"
    assert tags_custom.category == "Sensory Regulation"
    assert "NAEYC" in tags_custom.entities
    assert tags_custom.evidence_source == "NAEYC"

    layer2 = tags_custom.to_layer2_dict()
    assert set(layer2.keys()) == {
        "age_band",
        "neurotypes",
        "cognitive_domains",
        "support_focus",
        "audience",
        "doc_type",
        "category",
        "is_deprecated",
    }

    # Legacy singular keyword compatibility
    tags_singular = ChunkMetadataTags(neurotype="Dyslexia", cognitive_domain="Phonological Awareness").normalize()
    assert tags_singular.neurotypes == ["Dyslexia"]
    assert tags_singular.cognitive_domains == ["Phonological Awareness"]

    schema = ChunkMetadataTags.model_json_schema()
    for field_name in (
        "domain_terminology",
        "summary",
        "age_band",
        "neurotypes",
        "cognitive_domains",
        "support_focus",
        "audience",
        "doc_type",
        "category",
        "is_deprecated",
        "entities",
        "evidence_source",
    ):
        assert field_name in schema["properties"]

    json_str = tags_custom.model_dump_json()
    reconstructed = ChunkMetadataTags.model_validate_json(json_str)
    assert reconstructed.neurotypes == ["Autism", "ADHD"]
    assert reconstructed.cognitive_domains == ["Tactile Processing", "Emotional Regulation", "Executive Function"]
    assert reconstructed.age_band == "2-6"
    assert reconstructed.evidence_source == "NAEYC"


def test_format_prepended_chunk_text():
    """Verify format_prepended_chunk_text injects ONLY Layer 1 semantic signals before embedding."""
    raw_text = "Responsive scaffolding offers an optional invitation the learner may ignore."

    prepended = format_prepended_chunk_text(
        chunk_text=raw_text,
        headings=["Vygotsky and responsive scaffolding", "Autonomy"],
        domain_terminology=["Zone of Proximal Development", "Responsive Scaffolding"],
        summary="Contingent scaffolding preserves learner autonomy during early childhood activities.",
    )

    assert prepended.startswith("[Semantic Context | ")
    assert "Headings: Vygotsky and responsive scaffolding > Autonomy" in prepended
    assert "Domain Terminology: Zone of Proximal Development, Responsive Scaffolding" in prepended
    assert "Summary: Contingent scaffolding preserves learner autonomy during early childhood activities." in prepended
    assert "Neurotypes:" not in prepended
    assert "Age Band:" not in prepended
    assert "Document:" not in prepended
    assert "\n\n" in prepended
    assert raw_text in prepended

    partial = format_prepended_chunk_text(
        chunk_text=raw_text,
        headings=["Overview"],
    )
    assert "Headings: Overview" in partial
    assert "Summary:" not in partial
    assert raw_text in partial

    assert format_prepended_chunk_text(chunk_text=raw_text) == raw_text


def test_processed_chunk_embedding_text_with_prepended_metadata():
    """Verify ProcessedChunk partitions 3 layers cleanly with zero duplicate fields in Qdrant payload."""
    metadata = ChunkMetadata(
        source_file="SAFE_LLM_REFLECTION_PROMPT.md",
        page_numbers=[1],
        headings=["Optional LLM Reflection Prompt", "Guardrails"],
        domain_terminology=["Non-Diagnostic Guardrails", "Emotional Regulation"],
        summary="Session logs are adult reflection aids, never child evaluations or diagnoses.",
        neurotypes=["Autism", "Neurodivergent"],
        age_band="2-6",
        cognitive_domains=["Emotional Regulation", "Fine Motor Control"],
        support_focus="Clinical Guardrails",
        audience="Caregiver",
        doc_type="Reflection Prompt",
        category="Clinical Guardrails",
        entities=["CDC"],
        evidence_source="CDC",
        is_deprecated=False,
    )

    chunk = ProcessedChunk(
        chunk_id="SAFE_LLM_REFLECTION_PROMPT.md#chunk_00001",
        index=0,
        text="Do not infer emotion, mood, trauma, or developmental stage from colors.",
        contextualized_text="Guardrails\nDo not infer emotion, mood, trauma, or developmental stage from colors.",
        metadata=metadata,
    )

    assert chunk.embedding_text == chunk.contextualized_text

    prepended = format_prepended_chunk_text(
        chunk_text=chunk.contextualized_text,
        headings=metadata.headings,
        domain_terminology=metadata.domain_terminology,
        summary=metadata.summary,
    )
    chunk.prepended_text = prepended
    chunk.metadata.prepended_metadata_header = prepended.split("\n\n", 1)[0]

    assert chunk.embedding_text == prepended
    assert "Non-Diagnostic Guardrails" in chunk.embedding_text
    assert chunk.metadata.prepended_metadata_header.startswith("[Semantic Context |")

    layered = chunk.to_layered_dict(document_id="doc-safe-prompt")
    assert set(layered["layer_1_semantic"].keys()) == {
        "summary",
        "contextualized_text",
        "headings",
        "domain_terminology",
    }
    assert set(layered["layer_2_structured"].keys()) == {
        "age_band",
        "neurotypes",
        "cognitive_domains",
        "support_focus",
        "audience",
        "doc_type",
        "category",
        "is_deprecated",
    }
    assert set(layered["layer_3_traceability"].keys()) == {
        "document_id",
        "chunk_id",
        "source_file",
        "page_numbers",
        "entities",
        "evidence_source",
        "raw_text",
    }

    lc_doc = chunk.to_langchain_document()
    assert lc_doc.page_content == prepended
    assert lc_doc.metadata["prepended_metadata_header"] == chunk.metadata.prepended_metadata_header
    assert "Autism" in lc_doc.metadata["structured_metadata_text"]
    assert lc_doc.metadata["neurotypes"] == ["Autism", "Neurodivergent"]
    assert lc_doc.metadata["cognitive_domains"] == ["Emotional Regulation", "Fine Motor Control"]
    assert lc_doc.metadata["age_band"] == "2-6"
    assert lc_doc.metadata["evidence_source"] == "CDC"

    q_payload = chunk.to_qdrant_payload(document_id="doc-safe-prompt")
    assert q_payload["prepended_metadata_header"] == chunk.metadata.prepended_metadata_header
    assert "Autism" in q_payload["structured_metadata_text"]
    assert "CDC" in q_payload["structured_metadata_text"]
    assert q_payload["neurotypes"] == ["Autism", "Neurodivergent"]
    assert q_payload["cognitive_domains"] == ["Emotional Regulation", "Fine Motor Control"]
    assert q_payload["age_band"] == "2-6"
    assert q_payload["evidence_source"] == "CDC"
    assert q_payload["raw_text"] == chunk.text
    # Ensure zero duplicated fields on Qdrant payload
    for forbidden_dup in (
        "text",
        "neurotype",
        "cognitive_domain",
        "structured_metadata",
        "attributes",
        "qdrant_point_id",
        "mysql_table",
        "mysql_chunk_ref",
        "summary",
        "contextualized_text",
        "headings",
        "domain_terminology",
    ):
        assert forbidden_dup not in q_payload


def test_fallback_heuristic_tags_multi_neurotype_and_specific_cognitive_domains():
    """Verify deterministic heuristic captures multiple neurotypes, granular cognitive domains, Layer 1 terminology & Layer 3 evidence_source."""
    neuro_text = (
        "Prefrontal cortex maturation in ADHD and Autism learners aged 6-12 influences "
        "executive function, working memory, cognitive flexibility, and inhibitory control during transitions."
    )
    tags_neuro = _fallback_heuristic_tags(neuro_text, document_title="Executive_Function_Guide.md")
    assert "ADHD" in tags_neuro.neurotypes
    assert "Autism" in tags_neuro.neurotypes
    assert tags_neuro.age_band == "6-12"
    assert "Working Memory" in tags_neuro.cognitive_domains
    assert "Inhibitory Control" in tags_neuro.cognitive_domains
    assert "Cognitive Flexibility" in tags_neuro.cognitive_domains
    assert "Executive Function" in tags_neuro.cognitive_domains
    assert "Prefrontal Cortex".lower() in tags_neuro.domain_terminology
    assert tags_neuro.category == "Developmental Neuroscience"
    assert tags_neuro.is_deprecated is False

    sensory_text = (
        "According to NAEYC, for autistic children ages 2-6 with tactile hypersensitivity, "
        "sensory-friendly process art supports choice-driven autonomy and co-regulation without forced touch."
    )
    tags_sensory = _fallback_heuristic_tags(sensory_text, document_title="Sensory_Process_Art.md")
    assert "Autism" in tags_sensory.neurotypes
    assert "Sensory Processing" in tags_sensory.neurotypes
    assert tags_sensory.age_band == "2-6"
    assert "Tactile Processing" in tags_sensory.cognitive_domains
    assert "Co-Regulation" in tags_sensory.cognitive_domains
    assert "Pretend & Process Play" in tags_sensory.cognitive_domains
    assert "Self-Directed Autonomy" in tags_sensory.cognitive_domains
    assert "open-ended process art" in tags_sensory.domain_terminology
    assert tags_sensory.support_focus == "Process Art"
    assert tags_sensory.category == "Sensory Regulation"
    assert tags_sensory.evidence_source == "NAEYC"

    dep_text = (
        "Note: Rigid projective color-key scoring of children's drawings is deprecated and debunked; "
        "it is not a diagnosis."
    )
    tags_dep = _fallback_heuristic_tags(dep_text, document_title="Clinical_Guardrails_Notes.md")
    assert tags_dep.is_deprecated is True
    assert "non-diagnostic reflection" in tags_dep.domain_terminology


def test_extract_chunk_tags_with_mocked_llm():
    """Verify extract_chunk_tags_with_llm parses 3-layer educational/neuroscience output."""
    mock_payload = _LLMChunkMetadataExtraction(
        domain_terminology=["Tactile Defensiveness", "Sensory Modulation"],
        summary="Optional, choice-driven tactile art supports sensory regulation without overstimulation.",
        age_band="2-6",
        neurotypes=["Autism", "Sensory Processing"],
        cognitive_domains=["Tactile Processing", "Emotional Regulation", "Self-Directed Autonomy"],
        support_focus="Sensory Accommodation",
        audience="Caregiver",
        doc_type="Activity Framework",
        category="Sensory Regulation",
        is_deprecated=False,
        entities=["NAEYC", "Vygotsky", "ZPD"],
        evidence_source="NAEYC",
    )

    class MockInteraction:
        output_text = mock_payload.model_dump_json()

    class MockInteractionsService:
        def create(self, **kwargs):
            return MockInteraction()

    class MockGenAIClient:
        def __init__(self, *args, **kwargs):
            self.interactions = MockInteractionsService()

    with patch("app.ingestion.metadata_optimizer.genai") as mock_genai:
        mock_genai.Client = MockGenAIClient
        extracted = extract_chunk_tags_with_llm(
            chunk_text="Choice-driven tactile art supports sensory regulation for autistic preschoolers.",
            document_title="Process_Art_Framework.md",
            api_key="mock-api-key",
        )

        assert extracted.domain_terminology == ["Tactile Defensiveness", "Sensory Modulation"]
        assert extracted.neurotypes == ["Autism", "Sensory Processing"]
        assert extracted.age_band == "2-6"
        assert extracted.cognitive_domains == ["Tactile Processing", "Emotional Regulation", "Self-Directed Autonomy"]
        assert extracted.support_focus == "Sensory Accommodation"
        assert extracted.audience == "Caregiver"
        assert "NAEYC" in extracted.entities
        assert extracted.evidence_source == "NAEYC"
        assert extracted.is_deprecated is False


def test_batch_extract_and_prepend_chunks():
    """Verify concurrent batch extraction injects Layer 1 semantics into embedding_text and preserves Layer 2/3 metadata."""
    chunks = [
        ProcessedChunk(
            chunk_id="research_notes.md#chunk_00000",
            index=0,
            text="Vygotsky defines the zone of proximal development to support contingent scaffolding for educators.",
            contextualized_text="Scaffolding\nVygotsky defines the zone of proximal development to support contingent scaffolding for educators.",
            metadata=ChunkMetadata(
                source_file="research_notes.md",
                headings=["Vygotsky and responsive scaffolding"],
            ),
        ),
        ProcessedChunk(
            chunk_id="research_notes.md#chunk_00001",
            index=1,
            text="Outdated projective color symbolism is deprecated and superseded by validated developmental screening.",
            contextualized_text="Guardrails\nOutdated projective color symbolism is deprecated and superseded by validated developmental screening.",
            metadata=ChunkMetadata(
                source_file="research_notes.md",
                headings=["Drawings and emotion"],
            ),
        ),
    ]

    processed = batch_extract_and_prepend_chunks(
        chunks=chunks,
        document_title="research_notes.md",
        enable_llm=False,
        enable_prepending=True,
    )

    assert processed[0].metadata.category == "Pedagogy & Scaffolding"
    assert processed[0].metadata.support_focus == "Scaffolding"
    assert processed[0].metadata.audience == "Educator"
    assert processed[0].metadata.is_deprecated is False
    assert "Vygotsky" in processed[0].metadata.entities
    assert "zone of proximal development" in processed[0].metadata.domain_terminology
    assert processed[0].prepended_text is not None
    assert "[Semantic Context |" in processed[0].prepended_text
    assert "Headings: Vygotsky and responsive scaffolding" in processed[0].prepended_text
    assert "zone of proximal development" in processed[0].prepended_text
    assert processed[0].embedding_text == processed[0].prepended_text

    assert processed[1].metadata.is_deprecated is True
    assert "Deprecated: True" not in processed[1].prepended_text
    assert processed[1].embedding_text == processed[1].prepended_text


def test_chunker_extracts_prepends_and_inherits_document_context():
    """Verify chunker.py extracts multi-value metadata, merges doc context with local specificity, and builds payloads."""
    from app.ingestion.loader.load import MultimodalDocument

    doc = MultimodalDocument(
        file_path="Autism_Ages_2_6_Sensory_Play_Guide.md",
        file_name="Autism_Ages_2_6_Sensory_Play_Guide.md",
        file_extension=".md",
        plain_text=(
            "Caregiver guide for autistic children ages 2-6 focusing on tactile sensory processing.\n\n"
            "Offer calm fine motor grip tools and allow the child to pause or support emotional regulation."
        ),
        metadata={"title": "Autism Sensory Play Caregiver Guide"},
    )

    chunks = chunk_document(doc, max_tokens=30)
    assert len(chunks) >= 2

    # Second chunk doesn't repeat "autistic" or "2-6" in raw text, yet inherits Autism & 2-6
    # AND merges local specificity (Fine Motor Control, Emotional Regulation) with Tactile Processing!
    second = chunks[1]
    assert "autistic" not in second.text.lower()
    assert "Autism" in second.metadata.neurotypes
    assert second.metadata.age_band == "2-6"
    assert "Fine Motor Control" in second.metadata.cognitive_domains
    assert "Emotional Regulation" in second.metadata.cognitive_domains
    assert "Tactile Processing" in second.metadata.cognitive_domains
    assert second.metadata.audience == "Caregiver"
    # Layer 1 semantic context is prepended; Layer 2 filter labels stay out of dense embedding text
    assert "[Semantic Context |" in second.embedding_text
    assert "Summary:" in second.embedding_text
    assert "Neurotypes:" not in second.embedding_text

    payload = second.to_qdrant_payload(document_id="doc-autism-play")
    assert "Autism" in payload["neurotypes"]
    assert "Fine Motor Control" in payload["cognitive_domains"]
    assert payload["age_band"] == "2-6"
    assert payload["raw_text"] == second.text
    assert "Semantic Context" not in payload["raw_text"]
    assert payload["chunk_id"] == second.chunk_id
    assert payload["document_id"] == "doc-autism-play"
    assert "structured_metadata" not in payload
    assert "text" not in payload


def test_processor_embed_step_payload_references():
    """Verify LangChainIngestionWorkflow embeds Layer 1 and writes deduplicated Layer 2/3 Qdrant payload."""
    from app.ingestion.processor import LangChainIngestionWorkflow
    from app.ingestion.loader.load import MultimodalDocument

    doc = MultimodalDocument(
        file_path="ADHD_Scaffolding_Guide.md",
        file_name="ADHD_Scaffolding_Guide.md",
        file_extension=".md",
        plain_text="Responsive scaffolding supports executive function, working memory, and inhibitory control for ADHD learners.",
        metadata={"title": "ADHD Scaffolding Guide"},
    )

    workflow = LangChainIngestionWorkflow(
        enable_metadata_prepending=True,
        enable_llm_tagging=False,
    )

    with patch("app.ingestion.processor.embed_texts", return_value=[[0.1] * 768]):
        state = {
            "document": doc,
            "file_path": "ADHD_Scaffolding_Guide.md",
            "start_time": 0.0,
        }
        chunked_state = workflow._chunk_step(state)
        embedded_state = workflow._embed_step(chunked_state)

        entries = embedded_state["entries_to_index"]
        assert len(entries) > 0
        text_entry = next(e for e in entries if e.content_type == "text")

        assert "[Semantic Context |" in text_entry.text_to_embed
        assert "Domain Terminology:" in text_entry.text_to_embed
        assert "working memory" in text_entry.text_to_embed.lower()
        assert "Summary:" in text_entry.text_to_embed
        assert "Neurotypes:" not in text_entry.text_to_embed

        payload = text_entry.payload
        assert "ADHD" in payload["neurotypes"]
        assert "Executive Function" in payload["cognitive_domains"]
        assert "Working Memory" in payload["cognitive_domains"]
        assert "Inhibitory Control" in payload["cognitive_domains"]
        assert isinstance(payload["entities"], list)
        assert "evidence_source" in payload
        assert payload["is_deprecated"] is False
        assert "raw_text" in payload
        assert payload["prepended_metadata_header"] is not None
        assert payload["prepended_metadata_header"].startswith("[Semantic Context |")
        assert "ADHD" in payload["structured_metadata_text"]
        assert "Working Memory" in payload["structured_metadata_text"]
        assert "structured_metadata" not in payload


def test_multimodal_elements_inherit_metadata_and_prepend():
    """Verify table, image, and formula summary vectors embed Layer 1 and attach Layer 2/3 payload without duplicates."""
    from app.ingestion.processor import LangChainIngestionWorkflow
    from app.ingestion.loader.load import (
        ExtractedFormula,
        ExtractedImage,
        ExtractedTable,
        MultimodalDocument,
    )

    doc = MultimodalDocument(
        file_path="Autism_Ages_2_6_Sensory_Notes.md",
        file_name="Autism_Ages_2_6_Sensory_Notes.md",
        file_extension=".md",
        plain_text="Developmental neuroscience notes on autistic sensory processing for ages 2-6.",
        tables=[
            ExtractedTable(
                index=0,
                markdown="| Modality | Sensory Support |\n|---|---|\n| Tactile | Choice-driven clay |",
                data_rows=[["Modality", "Sensory Support"], ["Tactile", "Choice-driven clay"]],
                num_rows=1,
                num_cols=2,
                caption="Sensory Activity Options",
                page_no=2,
            )
        ],
        images=[
            ExtractedImage(
                index=0,
                caption="Co-Regulation Visual Cue Card",
                description="Calm visual choice board showing pause and sensory break options.",
                label="diagram",
                page_no=3,
            )
        ],
        formulas=[
            ExtractedFormula(
                index=0,
                latex=r"\text{ZPD} = \text{Assisted Capability} - \text{Independent Capability}",
                context="Vygotsky scaffolding span",
                page_no=4,
            )
        ],
    )

    workflow = LangChainIngestionWorkflow(
        enable_metadata_prepending=True,
        enable_llm_tagging=False,
    )

    with patch("app.ingestion.processor.embed_texts", return_value=[[0.1] * 768] * 4):
        state = {
            "document": doc,
            "file_path": "Autism_Ages_2_6_Sensory_Notes.md",
            "start_time": 0.0,
        }
        chunked_state = workflow._chunk_step(state)
        embedded_state = workflow._embed_step(chunked_state)

        entries = embedded_state["entries_to_index"]
        by_type = {e.content_type: e for e in entries}
        assert {"text", "table_summary", "image_summary", "formula_summary"} <= set(by_type.keys())

        for ctype in ("table_summary", "image_summary", "formula_summary"):
            entry = by_type[ctype]
            assert "[Semantic Context |" in entry.text_to_embed
            assert "Headings:" in entry.text_to_embed
            assert "Domain Terminology:" in entry.text_to_embed
            assert "Summary:" not in entry.text_to_embed  # raw_summary already is the summary
            assert "Autism" in entry.payload["neurotypes"]
            assert entry.payload["age_band"] == "2-6"
            assert "raw_text" in entry.payload
            assert "evidence_source" in entry.payload
            assert "structured_metadata" not in entry.payload
            assert entry.payload["prepended_metadata_header"] is not None
            assert entry.payload["prepended_metadata_header"].startswith("[Semantic Context |")
            assert "Autism" in entry.payload["structured_metadata_text"]


def test_retrieve_similar_chunks_with_metadata_filters_and_reference_context():
    """Verify retrieve_similar_chunks maps singular/plural filters and hydrates Layer 1 from MySQL when omitted in Qdrant."""
    from app.ingestion.processor import retrieve_similar_chunks

    mock_hit_point = MagicMock()
    mock_hit_point.id = "point-123"
    mock_hit_point.score = 0.92
    mock_hit_point.payload = {
        "content_type": "text",
        "document_id": "doc-research-001",
        "chunk_id": "research_notes.md#chunk_00000",
        "source_file": "research_notes.md",
        "page_numbers": [1],
        "neurotypes": ["Autism", "Sensory Processing"],
        "age_band": "2-6",
        "cognitive_domains": ["Tactile Processing", "Self-Directed Autonomy"],
        "support_focus": "Process Art",
        "audience": "Caregiver",
        "doc_type": "Research Notes",
        "category": "Sensory Regulation",
        "entities": ["NAEYC", "Vygotsky", "CDC"],
        "evidence_source": "NAEYC",
        "is_deprecated": False,
        "raw_text": "Process art emphasizes choice-driven exploration without predetermined products.",
        "model_used": "gemini-embedding-2",
    }

    mock_search_res = MagicMock()
    mock_search_res.points = [mock_hit_point]

    mock_qd_mgr = MagicMock()
    mock_qd_mgr.client.query_points.return_value = mock_search_res
    mock_qd_mgr.collection_name = "dyxi_stag"

    mock_mysql_mgr = MagicMock()
    mock_mysql_mgr.get_chunk_by_id.return_value = {
        "chunk_id": "research_notes.md#chunk_00000",
        "summary": "Open-ended process art supports autonomy and sensory comfort.",
        "contextualized_text": "Open-ended process art\nProcess art emphasizes choice-driven exploration without predetermined products.",
        "headings": ["Open-ended process art"],
        "domain_terminology": ["Process Art", "Tactile Defensiveness"],
    }
    mock_mysql_mgr.get_session.return_value.__enter__.return_value.query.return_value.filter.return_value.all.return_value = []

    with patch("app.ingestion.processor.embed_query", return_value=[0.05] * 768):
        hits = retrieve_similar_chunks(
            query="open-ended process art activities",
            top_k=1,
            qdrant_manager=mock_qd_mgr,
            mysql_manager=mock_mysql_mgr,
            category="Sensory Regulation",
            exclude_deprecated=True,
            entity="NAEYC",
            metadata_filters={"neurotype": "Autism", "age_band": "2-6", "cognitive_domain": "Tactile Processing"},
        )

        call_kwargs = mock_qd_mgr.client.query_points.call_args.kwargs
        q_filter = call_kwargs.get("query_filter")
        assert q_filter is not None
        assert len(q_filter.must) == 6  # neurotypes, age_band, cognitive_domains, is_deprecated, category, entities
        cond_keys = {c.key for c in q_filter.must}
        assert {"neurotypes", "cognitive_domains", "age_band", "is_deprecated", "category", "entities"} <= cond_keys

        assert len(hits) == 1
        hit = hits[0]
        assert hit["neurotypes"] == ["Autism", "Sensory Processing"]
        assert hit["cognitive_domains"] == ["Tactile Processing", "Self-Directed Autonomy"]
        assert hit["age_band"] == "2-6"
        assert hit["category"] == "Sensory Regulation"
        assert hit["evidence_source"] == "NAEYC"
        assert hit["summary"] == "Open-ended process art supports autonomy and sensory comfort."
        assert hit["domain_terminology"] == ["Process Art", "Tactile Defensiveness"]
        assert "NAEYC" in hit["entities"]

        llm_context = hit["formatted_context_for_llm"]
        assert "### [PASSAGE] research_notes.md#chunk_00000" in llm_context
        assert "Neurotypes: Autism, Sensory Processing" in llm_context
        assert "Cognitive Domains: Tactile Processing, Self-Directed Autonomy" in llm_context
        assert "Evidence Source: NAEYC" in llm_context
        assert "Age Band: 2-6" in llm_context


def test_mysql_chunk_storage_and_qdrant_hard_filtering(tmp_path):
    """End-to-end verification of 3-layer MySQL storage, hard-filtered retrieval, and BM25 structured metadata search."""
    from qdrant_client import QdrantClient
    from app.ingestion.loader.load import ExtractedTable, MultimodalDocument
    from app.ingestion.processor import (
        LangChainIngestionWorkflow,
        MySQLMetadataManager,
        QdrantVectorManager,
        build_qdrant_filter,
        retrieve_similar_chunks,
        search_structured_metadata_bm25,
    )

    # Verify build_qdrant_filter maps both singular and multi-value keys to Qdrant array fields
    qf = build_qdrant_filter({
        "neurotype": "Autism",
        "cognitive_domains": ["Tactile Processing", "Emotional Regulation"],
        "age_band": "2-6",
        "evidence_source": "NAEYC",
    })
    assert qf is not None
    keys = {cond.key: cond for cond in qf.must}
    assert keys["neurotypes"].match.value == "Autism"
    assert set(keys["cognitive_domains"].match.any) == {"Tactile Processing", "Emotional Regulation"}
    assert keys["age_band"].match.value == "2-6"
    assert keys["evidence_source"].match.value == "NAEYC"

    db_path = tmp_path / "test_neuro_rag.db"
    mysql_mgr = MySQLMetadataManager(database_url=f"sqlite:///{db_path}")

    qd_mgr = QdrantVectorManager.__new__(QdrantVectorManager)
    qd_mgr.endpoint = None
    qd_mgr.api_key = None
    qd_mgr.collection_name = "test_col"
    qd_mgr.client = QdrantClient(":memory:")

    doc_autism_adhd = MultimodalDocument(
        file_path=str(tmp_path / "Autism_ADHD_Ages_2_6_Sensory.md"),
        file_name="Autism_ADHD_Ages_2_6_Sensory.md",
        file_extension=".md",
        plain_text=(
            "Caregiver guide from NAEYC for autistic and ADHD children ages 2-6: sensory-friendly tactile process art "
            "supports emotional regulation and working memory without forced demands."
        ),
        tables=[
            ExtractedTable(
                index=0,
                markdown="| Activity | Accommodation |\n|---|---|\n| Finger painting | Optional brush alternative |",
                data_rows=[["Activity", "Accommodation"], ["Finger painting", "Optional brush alternative"]],
                num_rows=1,
                num_cols=2,
                caption="Tactile Accommodation Options",
                page_no=1,
            )
        ],
    )
    doc_dyslexia = MultimodalDocument(
        file_path=str(tmp_path / "Dyslexia_Ages_6_12_Reading.md"),
        file_name="Dyslexia_Ages_6_12_Reading.md",
        file_extension=".md",
        plain_text=(
            "Educator guide for dyslexic students ages 6-12: structured phonological awareness "
            "and decoding scaffolds."
        ),
    )

    workflow = LangChainIngestionWorkflow(
        mysql_manager=mysql_mgr,
        qdrant_manager=qd_mgr,
        collection_name="test_col",
        enable_metadata_prepending=True,
        enable_llm_tagging=False,
    )

    def _fake_embed(texts, **kwargs):
        return [[0.5, 0.5, 0.5, 0.5] for _ in texts]

    with patch("app.ingestion.processor.embed_texts", side_effect=_fake_embed):
        for d in (doc_autism_adhd, doc_dyslexia):
            s0 = {"document": d, "file_path": d.file_path, "start_time": 0.0}
            s1 = workflow._chunk_step(s0)
            s2 = workflow._embed_step(s1)
            workflow._store_step(s2)

    # Verify MySQL rag_chunk_metadata matches SECOND neurotype ("ADHD") and secondary cognitive domain ("Working Memory")!
    adhd_rows = mysql_mgr.query_chunks_by_metadata(neurotype="ADHD", cognitive_domain="Working Memory")
    assert len(adhd_rows) == 1
    fetched_chunk = mysql_mgr.get_chunk_by_id(adhd_rows[0]["chunk_id"])
    assert fetched_chunk is not None
    assert "Autism" in fetched_chunk["neurotypes"]
    assert "ADHD" in fetched_chunk["neurotypes"]
    assert "Tactile Processing" in fetched_chunk["cognitive_domains"]
    assert "Working Memory" in fetched_chunk["cognitive_domains"]
    assert fetched_chunk["evidence_source"] == "NAEYC"
    assert fetched_chunk["prepended_metadata_header"] is not None
    assert "ADHD" in fetched_chunk["structured_metadata_text"]
    assert len(fetched_chunk["domain_terminology"]) > 0
    assert "Semantic Context" not in fetched_chunk["raw_text"]

    # Simulate future LLMQuery router filtering by secondary neurotype + secondary cognitive domain:
    with patch("app.ingestion.processor.embed_query", return_value=[0.5, 0.5, 0.5, 0.5]):
        hits = retrieve_similar_chunks(
            query="sensory-friendly process art activities",
            top_k=5,
            collection_name="test_col",
            qdrant_manager=qd_mgr,
            mysql_manager=mysql_mgr,
            metadata_filters={"neurotype": "ADHD", "cognitive_domain": "Working Memory", "age_band": "2-6"},
        )

    assert len(hits) == 2  # 1 text chunk + 1 table summary for doc_autism_adhd; Dyslexia 6-12 excluded!
    assert all("ADHD" in h["neurotypes"] and "Working Memory" in h["cognitive_domains"] for h in hits)
    assert all(h.get("prepended_metadata_header") is not None for h in hits)
    assert any(h["content_type"] == "table_summary" and "intact_table_markdown" in h for h in hits)
    assert any(
        h["content_type"] == "text"
        and "Neurotypes:" in h["formatted_context_for_llm"]
        and h.get("summary") is not None
        for h in hits
    )

    # Verify native Qdrant BM25 ranking over structured_metadata_text (no embedding model call required!)
    bm25_hits = search_structured_metadata_bm25(
        query="NAEYC Tactile Processing ADHD",
        top_k=5,
        collection_name="test_col",
        qdrant_manager=qd_mgr,
        mysql_manager=mysql_mgr,
        exclude_deprecated=True,
    )
    assert len(bm25_hits) >= 1
    assert bm25_hits[0]["score"] > 0
    assert "ADHD" in bm25_hits[0]["neurotypes"]
    assert "NAEYC" in bm25_hits[0]["structured_metadata_text"]

    wipe_stats = mysql_mgr.wipe_all_data()
    assert wipe_stats["chunks_deleted"] == 2


if __name__ == "__main__":
    test_chunk_metadata_tags_pydantic_schema()
    test_format_prepended_chunk_text()
    test_processed_chunk_embedding_text_with_prepended_metadata()
    test_fallback_heuristic_tags_multi_neurotype_and_specific_cognitive_domains()
    test_extract_chunk_tags_with_mocked_llm()
    test_batch_extract_and_prepend_chunks()
    test_chunker_extracts_prepends_and_inherits_document_context()
    test_processor_embed_step_payload_references()
    test_multimodal_elements_inherit_metadata_and_prepend()
    test_retrieve_similar_chunks_with_metadata_filters_and_reference_context()
    print("All educational & neuroscience metadata optimization tests PASSED!")
