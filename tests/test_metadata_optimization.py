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
    assert q_payload["summary"] == metadata.summary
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
    """Verify extract_chunk_tags_with_llm requests and preserves a detailed 2-4 sentence LLM summary and 3-layer fields."""
    detailed_summary = (
        "According to NAEYC guidance, optional and choice-driven tactile art supports sensory regulation "
        "in autistic children aged 2-6 without triggering tactile defensiveness or overstimulation. "
        "Caregivers should scaffold engagement within the child's Zone of Proximal Development (ZPD) by "
        "offering low-pressure material choices and respecting refusal rather than forcing touch. "
        "Observations from process art remain non-diagnostic reflections rather than clinical assessments."
    )
    mock_payload = _LLMChunkMetadataExtraction(
        domain_terminology=["Tactile Defensiveness", "Sensory Modulation"],
        summary=detailed_summary,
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

    captured_kwargs = {}

    class MockInteraction:
        output_text = mock_payload.model_dump_json()

    class MockInteractionsService:
        def create(self, **kwargs):
            captured_kwargs.update(kwargs)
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

        assert "2-4 sentence" in captured_kwargs["input"]
        assert extracted.summary == detailed_summary
        assert extracted.domain_terminology == ["Tactile Defensiveness", "Sensory Modulation"]
        assert extracted.neurotypes == ["Autism", "Sensory Processing"]
        assert extracted.age_band == "2-6"
        assert extracted.cognitive_domains == ["Tactile Processing", "Emotional Regulation", "Self-Directed Autonomy"]
        assert extracted.support_focus == "Sensory Accommodation"
        assert extracted.audience == "Caregiver"
        assert "NAEYC" in extracted.entities
        assert extracted.evidence_source == "NAEYC"
        assert extracted.is_deprecated is False

    # Verify fallback heuristic builds a multi-sentence detailed summary instead of a 140-char stub
    multi_sentence_text = (
        "Prefrontal cortex maturation in ADHD learners aged 6-12 influences working memory and inhibitory control. "
        "Predictable visual schedules and chunked task instructions lower cognitive load during transitions. "
        "Caregivers and educators can pair co-regulation prompts with brief sensory breaks to sustain engagement."
    )
    fallback_tags = _fallback_heuristic_tags(
        multi_sentence_text,
        document_title="Executive_Function_Support.md",
        headings=["Executive Function", "Transition Supports"],
    )
    assert fallback_tags.summary is not None
    assert len(fallback_tags.summary) > 140
    assert "working memory" in fallback_tags.summary.lower()
    assert "visual schedules" in fallback_tags.summary.lower()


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
    """Verify LangChainIngestionWorkflow prepares Layer 1 Documents and deduplicated Layer 2/3 metadata."""
    from qdrant_client import QdrantClient
    from app.ingestion.processor import LangChainIngestionWorkflow, create_qdrant_vector_store
    from app.ingestion.loader.load import MultimodalDocument

    doc = MultimodalDocument(
        file_path="ADHD_Scaffolding_Guide.md",
        file_name="ADHD_Scaffolding_Guide.md",
        file_extension=".md",
        plain_text="Responsive scaffolding supports executive function, working memory, and inhibitory control for ADHD learners.",
        metadata={"title": "ADHD Scaffolding Guide"},
    )

    vs = create_qdrant_vector_store(
        collection_name="test_payload_col",
        client=QdrantClient(":memory:"),
    )
    workflow = LangChainIngestionWorkflow(
        vector_store=vs,
        enable_metadata_prepending=True,
        enable_llm_tagging=False,
    )

    state = {
        "document": doc,
        "file_path": "ADHD_Scaffolding_Guide.md",
        "start_time": 0.0,
    }
    chunked_state = workflow._chunk_step(state)
    prepared_state = workflow._prepare_documents_step(chunked_state)

    docs = prepared_state["documents_to_index"]
    assert len(docs) > 0
    text_doc = next(d for d in docs if d.metadata.get("content_type") == "text")

    assert "[Semantic Context |" in text_doc.page_content
    assert "Domain Terminology:" in text_doc.page_content
    assert "working memory" in text_doc.page_content.lower()
    assert "Summary:" in text_doc.page_content
    assert "Neurotypes:" not in text_doc.page_content

    payload = text_doc.metadata
    assert "ADHD" in payload["neurotypes"]
    assert "Executive Function" in payload["cognitive_domains"]
    assert "Working Memory" in payload["cognitive_domains"]
    assert "Inhibitory Control" in payload["cognitive_domains"]
    assert isinstance(payload["entities"], list)
    assert all(v is not None for v in payload.values())  # None fields stripped for Qdrant/Weaviate parity
    assert payload["is_deprecated"] is False
    assert "raw_text" in payload
    assert payload["prepended_metadata_header"] is not None
    assert payload["prepended_metadata_header"].startswith("[Semantic Context |")
    assert isinstance(payload["summary"], str) and len(payload["summary"]) > 20
    assert "ADHD" in payload["structured_metadata_text"]
    assert "Working Memory" in payload["structured_metadata_text"]
    assert "structured_metadata" not in payload


def test_multimodal_elements_inherit_metadata_and_prepend():
    """Verify table, image, and formula summary Documents embed Layer 1 and attach Layer 2/3 metadata without duplicates."""
    from qdrant_client import QdrantClient
    from app.ingestion.processor import LangChainIngestionWorkflow, create_qdrant_vector_store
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

    vs = create_qdrant_vector_store(
        collection_name="test_mm_col",
        client=QdrantClient(":memory:"),
    )
    workflow = LangChainIngestionWorkflow(
        vector_store=vs,
        enable_metadata_prepending=True,
        enable_llm_tagging=False,
    )

    state = {
        "document": doc,
        "file_path": "Autism_Ages_2_6_Sensory_Notes.md",
        "start_time": 0.0,
    }
    chunked_state = workflow._chunk_step(state)
    prepared_state = workflow._prepare_documents_step(chunked_state)

    docs = prepared_state["documents_to_index"]
    by_type = {d.metadata["content_type"]: d for d in docs}
    assert {"text", "table_summary", "image_summary", "formula_summary"} <= set(by_type.keys())

    for ctype in ("table_summary", "image_summary", "formula_summary"):
        doc_item = by_type[ctype]
        assert "[Semantic Context |" in doc_item.page_content
        assert "Headings:" in doc_item.page_content
        assert "Domain Terminology:" in doc_item.page_content
        assert "Summary:" not in doc_item.page_content  # raw_summary already is the summary
        assert "Autism" in doc_item.metadata["neurotypes"]
        assert doc_item.metadata["age_band"] == "2-6"
        assert "raw_text" in doc_item.metadata
        assert all(v is not None for v in doc_item.metadata.values())
        assert "structured_metadata" not in doc_item.metadata
        assert doc_item.metadata["prepended_metadata_header"] is not None
        assert doc_item.metadata["prepended_metadata_header"].startswith("[Semantic Context |")
        assert isinstance(doc_item.metadata["summary"], str) and len(doc_item.metadata["summary"]) > 10
        assert "Autism" in doc_item.metadata["structured_metadata_text"]


def test_retrieve_similar_chunks_with_metadata_filters_and_reference_context():
    """Verify retrieve_similar_chunks maps singular/plural filters via QdrantVectorStore and hydrates Layer 1 from MySQL."""
    from langchain_core.documents import Document
    from app.ingestion.processor import retrieve_similar_chunks

    mock_doc = Document(
        page_content="Process art emphasizes choice-driven exploration without predetermined products.",
        metadata={
            "_id": "point-123",
            "_collection_name": "dyxi_stag",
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
        },
    )

    mock_vs = MagicMock()
    mock_vs.collection_name = "dyxi_stag"
    mock_vs.embeddings = MagicMock()
    mock_vs.similarity_search_with_score.return_value = [(mock_doc, 0.92)]

    mock_mysql_mgr = MagicMock()
    mock_mysql_mgr.get_chunk_by_id.return_value = {
        "chunk_id": "research_notes.md#chunk_00000",
        "summary": "Open-ended process art supports autonomy and sensory comfort.",
        "contextualized_text": "Open-ended process art\nProcess art emphasizes choice-driven exploration without predetermined products.",
        "headings": ["Open-ended process art"],
        "domain_terminology": ["Process Art", "Tactile Defensiveness"],
    }
    mock_mysql_mgr.get_session.return_value.__enter__.return_value.query.return_value.filter.return_value.all.return_value = []

    hits = retrieve_similar_chunks(
        query="open-ended process art activities",
        top_k=1,
        vector_store=mock_vs,
        mysql_manager=mock_mysql_mgr,
        category="Sensory Regulation",
        exclude_deprecated=True,
        entity="NAEYC",
        metadata_filters={"neurotype": "Autism", "age_band": "2-6", "cognitive_domain": "Tactile Processing"},
    )

    call_kwargs = mock_vs.similarity_search_with_score.call_args.kwargs
    q_filter = call_kwargs.get("filter")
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
    """End-to-end verification of 3-layer MySQL storage, hard-filtered retrieval via QdrantVectorStore, and BM25 structured metadata search."""
    from langchain_core.embeddings import Embeddings
    from qdrant_client import QdrantClient
    from app.ingestion.loader.load import ExtractedTable, MultimodalDocument
    from app.ingestion.processor import (
        LangChainIngestionWorkflow,
        MySQLMetadataManager,
        build_qdrant_filter,
        create_qdrant_vector_store,
        retrieve_similar_chunks,
        search_structured_metadata_bm25,
    )

    class FakeEmbeddings(Embeddings):
        def embed_documents(self, texts):
            return [[0.5, 0.5, 0.5, 0.5] for _ in texts]

        def embed_query(self, text):
            return [0.5, 0.5, 0.5, 0.5]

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

    vs = create_qdrant_vector_store(
        collection_name="test_col",
        client=QdrantClient(":memory:"),
        embedding=FakeEmbeddings(),
        dimension=4,
    )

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
        vector_store=vs,
        collection_name="test_col",
        dimension=4,
        enable_metadata_prepending=True,
        enable_llm_tagging=False,
    )
    assert workflow.vector_store is vs

    for d in (doc_autism_adhd, doc_dyslexia):
        s0 = {"document": d, "file_path": d.file_path, "start_time": 0.0}
        s1 = workflow._chunk_step(s0)
        s2 = workflow._prepare_documents_step(s1)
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
    hits = retrieve_similar_chunks(
        query="sensory-friendly process art activities",
        top_k=5,
        collection_name="test_col",
        vector_store=vs,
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
        vector_store=vs,
        mysql_manager=mysql_mgr,
        exclude_deprecated=True,
    )
    assert len(bm25_hits) >= 1
    assert bm25_hits[0]["score"] > 0
    assert "ADHD" in bm25_hits[0]["neurotypes"]
    assert "NAEYC" in bm25_hits[0]["structured_metadata_text"]

    # Guard edge cases: empty query or non-positive top_k return [] safely
    assert retrieve_similar_chunks("   ", top_k=5, vector_store=vs, mysql_manager=mysql_mgr) == []
    assert retrieve_similar_chunks("sensory", top_k=0, vector_store=vs, mysql_manager=mysql_mgr) == []
    assert search_structured_metadata_bm25("ADHD", top_k=0, vector_store=vs, mysql_manager=mysql_mgr) == []

    wipe_stats = mysql_mgr.wipe_all_data()
    assert wipe_stats["chunks_deleted"] == 2


def test_lower_google_model_and_docling_chunk_relationships(tmp_path):
    """Verify lower Google model defaults ('gemini-3.1-flash-lite' / 'gemini-2.5-flash-lite') and Docling relationship breadcrumbs."""
    from docling_core.types.doc import DoclingDocument, DocItemLabel, GroupLabel
    from app.config import settings
    from app.ingestion.chunking.chunker import chunk_document
    from app.ingestion.processor import MySQLMetadataManager

    assert settings.METADATA_EXTRACTION_MODEL == "gemini-3.1-flash-lite"
    assert settings.METADATA_EXTRACTION_FALLBACK_MODEL == "gemini-2.5-flash-lite"

    attempted_models = []

    class MockInteractionsService:
        def create(self, **kwargs):
            attempted_models.append(kwargs.get("model"))
            raise RuntimeError("Simulated primary failure to verify fallback order")

    class MockGenAIClient:
        def __init__(self, *args, **kwargs):
            self.interactions = MockInteractionsService()

    with patch("app.ingestion.metadata_optimizer.genai") as mock_genai:
        mock_genai.Client = MockGenAIClient
        extract_chunk_tags_with_llm(
            chunk_text="Visual schedules reduce working memory demands during classroom transitions.",
            document_title="Executive_Support.md",
            api_key="mock-api-key",
        )

    assert attempted_models == ["gemini-3.1-flash-lite", "gemini-2.5-flash-lite"]

    # Verify Docling HybridChunker captures self_ref, parent.cref, labels, headings & inter-chunk breadcrumbs
    dl_doc = DoclingDocument(name="docling_rel_guide.md")
    h1 = dl_doc.add_heading(text="Chapter 1: Executive Function")
    g1 = dl_doc.add_group(label=GroupLabel.LIST, parent=h1)
    dl_doc.add_list_item(
        text="Step 1: Visual schedules lower cognitive load for ADHD learners aged 6-12.",
        parent=g1,
    )
    dl_doc.add_list_item(
        text="Step 2: Co-regulation prompts ease transitions.",
        parent=g1,
    )
    h2 = dl_doc.add_heading(text="1.1 Sensory Transition Strategies", level=2, parent=h1)
    dl_doc.add_text(
        label=DocItemLabel.PARAGRAPH,
        text="A quiet pause space helps modulate tactile and auditory sensory input safely.",
        parent=h2,
    )

    chunks = chunk_document(
        dl_doc,
        max_tokens=120,
        enable_metadata_optimization=True,
        enable_llm_tagging=False,
    )
    assert len(chunks) == 2

    c0, c1 = chunks[0], chunks[1]
    assert c0.metadata.section_path == "Chapter 1: Executive Function"
    assert c1.metadata.section_path == "Chapter 1: Executive Function > 1.1 Sensory Transition Strategies"

    # Sequential neighbor links
    assert c0.metadata.prev_chunk_id is None
    assert c0.metadata.next_chunk_id == c1.chunk_id
    assert c1.metadata.prev_chunk_id == c0.chunk_id
    assert c1.metadata.next_chunk_id is None

    # Heading parent link (c1 is subsection under c0's Chapter 1 heading)
    assert c1.metadata.parent_chunk_id == c0.chunk_id
    assert c1.chunk_id in c0.metadata.related_chunk_ids
    assert c0.chunk_id in c1.metadata.related_chunk_ids

    # Docling item pointer breadcrumbs
    assert "#/texts/1" in c0.metadata.docling_self_refs
    assert "#/groups/0" in c0.metadata.docling_parent_refs
    assert "list_item" in c0.metadata.docling_labels
    assert "#/texts/3" in c1.metadata.docling_parent_refs
    assert "paragraph" in c1.metadata.docling_labels

    # Qdrant payload, LangChain Document, and MySQL persistence preserve breadcrumbs without duplicates
    q_payload = c1.to_qdrant_payload(document_id="doc-rel-001")
    assert q_payload["section_path"] == c1.metadata.section_path
    assert q_payload["prev_chunk_id"] == c0.chunk_id
    assert q_payload["parent_chunk_id"] == c0.chunk_id
    assert c0.chunk_id in q_payload["related_chunk_ids"]
    assert "#/texts/3" in q_payload["docling_parent_refs"]
    assert "chunk_relationships" not in q_payload

    lc_doc = c1.to_langchain_document()
    assert lc_doc.metadata["prev_chunk_id"] == c0.chunk_id
    assert lc_doc.metadata["docling_labels"] == ["paragraph"]

    db_path = tmp_path / "test_docling_rels.db"
    mysql_mgr = MySQLMetadataManager(database_url=f"sqlite:///{db_path}")
    stored_count = mysql_mgr.store_document_chunks("doc-rel-001", chunks)
    assert stored_count == 2
    persisted = mysql_mgr.get_chunk_by_id(c1.chunk_id)
    assert persisted is not None
    assert persisted["section_path"] == c1.metadata.section_path
    assert persisted["prev_chunk_id"] == c0.chunk_id
    assert persisted["parent_chunk_id"] == c0.chunk_id
    assert c0.chunk_id in persisted["related_chunk_ids"]
    assert "#/texts/3" in persisted["docling_parent_refs"]
    assert persisted["docling_labels"] == ["paragraph"]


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
