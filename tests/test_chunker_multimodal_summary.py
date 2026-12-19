"""Unit tests for low-level Google LLM image and table extraction & summarization in chunker.py."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

from docling_core.types.doc import DoclingDocument, TableCell, TableData
from docling_core.types.io import DocumentStream
from PIL import Image

from app.ingestion.chunking.chunker import (
    chunk_docling_document,
    chunk_document,
    stream_chunks,
    summarize_image_with_low_level_llm,
    summarize_table_with_low_level_llm,
)
from app.ingestion.loader.load import ExtractedImage, ExtractedTable, MultimodalDocument


def _make_png_bytes(color=(30, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_chunk_document_standalone_image_file_uses_low_level_llm_and_stores_page_content(tmp_path):
    """Image files passed to chunk_document should invoke low-level Google LLM and store summary in page_content."""
    img_path = tmp_path / "sensory_regulation_chart.png"
    img_path.write_bytes(_make_png_bytes())

    expected_summary = (
        "Explanation: Bar chart comparing tactile vs auditory regulation scores across age bands 2-6. "
        "Interpretation: Choice-driven tactile activities correlate with 35% higher sustained engagement. "
        "Summary: Tactile choice boards significantly improve sensory regulation in ages 2-6."
    )
    captured_calls = []

    class MockInteraction:
        output_text = expected_summary

    class MockInteractions:
        def create(self, **kwargs):
            captured_calls.append(kwargs)
            return MockInteraction()

    class MockClient:
        def __init__(self, *args, **kwargs):
            self.interactions = MockInteractions()

    with patch("app.ingestion.chunking.chunker.genai") as mock_genai:
        mock_genai.Client = MockClient
        chunks = chunk_document(
            img_path,
            enable_metadata_optimization=True,
            enable_llm_tagging=False,
            multimodal_api_key="test-key",
        )

    assert len(chunks) == 1
    chunk = chunks[0]

    assert len(captured_calls) == 1
    assert captured_calls[0]["model"] == "gemini-3.1-flash-lite"
    inp = captured_calls[0]["input"]
    assert isinstance(inp, list)
    assert any(part.get("type") == "image" and part.get("mime_type") == "image/png" for part in inp)
    text_prompt = next(part["text"] for part in inp if part.get("type") == "text")
    assert "Explanation" in text_prompt
    assert "Interpretation" in text_prompt
    assert "Summary" in text_prompt

    # Summary must be stored in page_content across all representations
    assert chunk.metadata.content_type == "image_summary"
    assert chunk.metadata.summary == expected_summary
    assert chunk.page_content == expected_summary
    assert chunk.to_dict()["page_content"] == expected_summary
    assert chunk.to_vector_payload("doc-img-1")["page_content"] == expected_summary
    assert chunk.to_qdrant_payload("doc-img-1")["page_content"] == expected_summary
    assert expected_summary in chunk.to_langchain_document().page_content
    assert expected_summary in chunk.to_weaviate_properties("doc-img-1")["page_content"]


def test_chunk_docling_document_extracts_and_summarizes_tables_and_pictures():
    """DoclingDocument tables and PictureItems should be summarized by low-level Google LLM into page_content."""
    dl_doc = DoclingDocument(name="neuro_metrics.pdf")
    dl_doc.add_heading(text="Sensory Intervention Outcomes")
    td = TableData(
        num_rows=2,
        num_cols=2,
        table_cells=[
            TableCell(
                text="Strategy",
                start_row_offset_idx=0,
                end_row_offset_idx=1,
                start_col_offset_idx=0,
                end_col_offset_idx=1,
                column_header=True,
            ),
            TableCell(
                text="Engagement",
                start_row_offset_idx=0,
                end_row_offset_idx=1,
                start_col_offset_idx=1,
                end_col_offset_idx=2,
                column_header=True,
            ),
            TableCell(
                text="Process Art",
                start_row_offset_idx=1,
                end_row_offset_idx=2,
                start_col_offset_idx=0,
                end_col_offset_idx=1,
            ),
            TableCell(
                text="92%",
                start_row_offset_idx=1,
                end_row_offset_idx=2,
                start_col_offset_idx=1,
                end_col_offset_idx=2,
            ),
        ],
    )
    dl_doc.add_table(data=td)
    dl_doc.add_picture()

    table_summary = (
        "Explanation: Table listing sensory strategies and engagement rates. "
        "Interpretation: Process Art achieved 92% engagement. "
        "Summary: Process Art yields high learner engagement (92%)."
    )
    image_summary = (
        "Explanation: Diagram illustrating co-regulation transitions. "
        "Interpretation: Visual cues reduce transition friction. "
        "Summary: Visual co-regulation cue diagram."
    )

    calls = []

    class MockResp:
        def __init__(self, text):
            self.output_text = text

    class MockInteractions:
        def create(self, **kwargs):
            calls.append(kwargs)
            inp = kwargs["input"]
            if isinstance(inp, list):
                return MockResp(image_summary)
            return MockResp(table_summary)

    class MockClient:
        def __init__(self, *args, **kwargs):
            self.interactions = MockInteractions()

    with patch("app.ingestion.chunking.chunker.genai") as mock_genai:
        mock_genai.Client = MockClient
        chunks = chunk_docling_document(
            dl_doc=dl_doc,
            source_file="neuro_metrics.pdf",
            multimodal_api_key="test-key",
        )

    by_type = {c.metadata.content_type: c for c in chunks}
    assert "table_summary" in by_type
    assert "image_summary" in by_type

    tbl_chunk = by_type["table_summary"]
    assert tbl_chunk.page_content == table_summary
    assert tbl_chunk.metadata.summary == table_summary
    assert tbl_chunk.to_dict()["page_content"] == table_summary
    assert tbl_chunk.to_vector_payload("doc-tbl")["page_content"] == table_summary
    assert "Process Art" in tbl_chunk.text  # raw markdown preserved

    img_chunk = by_type["image_summary"]
    # PictureItem without raster image uses deterministic fallback cleanly
    assert img_chunk.page_content is not None and len(img_chunk.page_content) > 10
    assert img_chunk.to_dict()["page_content"] == img_chunk.page_content


def test_multimodal_document_image_and_table_only_and_stream_chunks():
    """MultimodalDocument with only images/tables and DocumentStream images should emit LLM summaries in page_content."""
    pil_img = Image.new("RGB", (32, 32), color=(200, 100, 50))
    mm_doc = MultimodalDocument(
        file_name="data_bundle.xlsx",
        file_extension=".xlsx",
        tables=[
            ExtractedTable(
                index=0,
                markdown="| Age | Support |\n|---|---|\n| 2-4 | Tactile Bin |",
                data_rows=[["Age", "Support"], ["2-4", "Tactile Bin"]],
                num_rows=1,
                num_cols=2,
                caption="Age Support Matrix",
                page_no=1,
            )
        ],
        images=[
            ExtractedImage(
                index=0,
                caption="Visual Schedule Card",
                label="diagram",
                page_no=1,
                image=pil_img,
            )
        ],
    )

    attempted_models = []

    class MockResp:
        def __init__(self, text):
            self.text = text

    class MockModels:
        def generate_content(self, **kwargs):
            attempted_models.append(kwargs["model"])
            if kwargs["model"] == "gemini-3.1-flash-lite":
                raise RuntimeError("Simulated primary failure")
            return MockResp("Fallback LLM explanation, interpretation, and summary.")

    class MockClientFallbackOnly:
        def __init__(self, *args, **kwargs):
            self.models = MockModels()

    with patch("app.ingestion.chunking.chunker.genai") as mock_genai, patch(
        "app.ingestion.chunking.chunker.genai_types"
    ) as mock_types:
        mock_genai.Client = MockClientFallbackOnly
        mock_types.Part.from_bytes.return_value = "IMG_PART"
        chunks = chunk_document(
            mm_doc,
            enable_metadata_optimization=False,
            multimodal_api_key="test-key",
        )

    assert len(chunks) == 2
    assert {c.metadata.content_type for c in chunks} == {"image_summary", "table_summary"}
    for c in chunks:
        assert c.page_content == "Fallback LLM explanation, interpretation, and summary."
        assert c.to_langchain_document().page_content == "Fallback LLM explanation, interpretation, and summary."

    # Verify fallback to gemini-3.5-flash-lite was attempted
    assert attempted_models == [
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
    ]

    # Verify stream_chunks on an image DocumentStream
    stream = DocumentStream(name="flowchart.png", stream=io.BytesIO(_make_png_bytes()))
    stream_summary = "Flowchart explanation, interpretation, and summary."

    class MockInteractionStream:
        output_text = stream_summary

    class MockStreamClient:
        def __init__(self, *args, **kwargs):
            self.interactions = type(
                "Interactions",
                (),
                {"create": lambda self, **kw: MockInteractionStream()},
            )()

    with patch("app.ingestion.chunking.chunker.genai") as mock_genai:
        mock_genai.Client = MockStreamClient
        streamed = list(
            stream_chunks(
                stream,
                enable_metadata_optimization=True,
                enable_llm_tagging=False,
                multimodal_api_key="test-key",
            )
        )

    assert len(streamed) == 1
    assert streamed[0].metadata.content_type == "image_summary"
    assert streamed[0].page_content == stream_summary
    assert stream_summary in streamed[0].to_langchain_document().page_content


def test_offline_fallback_image_and_table_summaries():
    """When Gemini client/API key is unavailable, deterministic summaries populate cleanly."""
    with patch("app.ingestion.chunking.chunker.genai", None):
        img_sum = summarize_image_with_low_level_llm(
            image=_make_png_bytes(),
            caption="Sensory Flow",
            label="flowchart",
            api_key="",
        )
        assert "Sensory Flow" in img_sum

        tbl_sum = summarize_table_with_low_level_llm(
            table_markdown="| Col1 | Col2 |\n|---|---|\n| A | 10 |",
            data_rows=[["Col1", "Col2"], ["A", "10"]],
            caption="Score Table",
            api_key="",
        )
        assert "Score Table" in tbl_sum
        assert "Col1" in tbl_sum


def test_docling_image_base64_and_folder_differentiation_in_chunker_payloads(tmp_path):
    """Docling images must include base64_uri and all chunk payloads must differentiate by source_folder."""
    game_dir = tmp_path / "game"
    game_dir.mkdir(parents=True, exist_ok=True)
    img_path = game_dir / "board_layout.png"
    img_path.write_bytes(_make_png_bytes(color=(10, 200, 140)))

    with patch("app.ingestion.chunking.chunker.genai", None):
        chunks = chunk_document(
            img_path,
            enable_metadata_optimization=True,
            enable_llm_tagging=False,
        )

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.metadata.source_folder == "game"
    assert chunk.metadata.base64_uri is not None
    assert chunk.metadata.base64_uri.startswith("data:image/png;base64,")

    q_payload = chunk.to_qdrant_payload("doc-game-img")
    assert q_payload["source_folder"] == "game"
    assert "game" in q_payload["structured_metadata_text"]
    assert q_payload["base64_uri"].startswith("data:image/png;base64,")

    w_props = chunk.to_weaviate_properties("doc-game-img")
    assert w_props["source_folder"] == "game"
    assert w_props["base64_uri"].startswith("data:image/png;base64,")

    lc_doc = chunk.to_langchain_document()
    assert lc_doc.metadata["source_folder"] == "game"
    assert lc_doc.metadata["base64_uri"].startswith("data:image/png;base64,")

    # Verify DoclingDocument PictureItem with PIL image also attaches base64_uri & source_folder
    dl_doc = DoclingDocument(name="game_guide.pdf")
    pic = dl_doc.add_picture()
    pil_crop = Image.new("RGB", (20, 20), color=(255, 0, 128))
    with patch.object(type(pic), "get_image", return_value=pil_crop), patch(
        "app.ingestion.chunking.chunker.genai", None
    ):
        dl_chunks = chunk_docling_document(
            dl_doc=dl_doc,
            source_file=str(game_dir / "game_guide.pdf"),
        )
    assert len(dl_chunks) == 1
    pic_payload = dl_chunks[0].to_vector_payload("doc-dl-game")
    assert pic_payload["source_folder"] == "game"
    assert pic_payload["base64_uri"].startswith("data:image/png;base64,")
    assert pic_payload["image_summary"] == dl_chunks[0].metadata.image_summary
    assert "table_summary" not in pic_payload


def test_delimited_image_and_table_summaries_in_page_content_and_payload():
    """Verify image_summary and table_summary are appended to page_content with delimiters if absent and included in payloads."""
    from app.ingestion.chunking.chunker import ChunkMetadata, ProcessedChunk

    img_sum = "Visual flowchart depicting calm-down breathing steps."
    tbl_sum = "Comparison table of tactile vs auditory supports across ages 2-6."

    # 1. Mixed chunk initially lacking summaries in page_content
    mixed = ProcessedChunk(
        chunk_id="guide.pdf#chunk_00000",
        index=0,
        text="Caregivers can pair visual cues with structured sensory choices.",
        contextualized_text="Sensory Supports\nCaregivers can pair visual cues with structured sensory choices.",
        page_content="Sensory Supports\nCaregivers can pair visual cues with structured sensory choices.",
        metadata=ChunkMetadata(
            source_file="DATA/game/guide.pdf",
            image_summary=img_sum,
            table_summary=tbl_sum,
        ),
    )

    assert "---" in (mixed.page_content or "")
    assert f"[Image Summary]\n{img_sum}" in (mixed.page_content or "")
    assert f"[Table Summary]\n{tbl_sum}" in (mixed.page_content or "")
    assert mixed.page_content.count(img_sum) == 1
    assert mixed.page_content.count(tbl_sum) == 1

    payload = mixed.to_vector_payload("doc-mixed")
    assert payload["image_summary"] == img_sum
    assert payload["table_summary"] == tbl_sum
    assert "---" in payload["page_content"]
    assert img_sum in payload["page_content"]
    assert tbl_sum in payload["page_content"]

    lc_doc = mixed.to_langchain_document()
    assert "---" in lc_doc.page_content
    assert img_sum in lc_doc.page_content
    assert tbl_sum in lc_doc.page_content
    assert lc_doc.metadata["image_summary"] == img_sum
    assert lc_doc.metadata["table_summary"] == tbl_sum

    wv_props = mixed.to_weaviate_properties("doc-mixed")
    assert wv_props["image_summary"] == img_sum
    assert wv_props["table_summary"] == tbl_sum
    assert img_sum in wv_props["page_content"]
    assert tbl_sum in wv_props["page_content"]

    # 2. If summaries already exist in page_content, do NOT duplicate them
    already_has_img = ProcessedChunk(
        chunk_id="guide.pdf#chunk_00001",
        index=1,
        text=img_sum,
        contextualized_text=img_sum,
        page_content=img_sum,
        metadata=ChunkMetadata(
            source_file="DATA/game/guide.pdf",
            content_type="image_summary",
            image_summary=img_sum,
        ),
    )
    assert already_has_img.page_content == img_sum
    assert already_has_img.resolved_page_content == img_sum
    assert already_has_img.to_vector_payload("doc-img")["image_summary"] == img_sum
    assert "table_summary" not in already_has_img.to_vector_payload("doc-img")

    # 3. Pure text chunk with neither summary omits both fields from payload
    text_only = ProcessedChunk(
        chunk_id="guide.pdf#chunk_00002",
        index=2,
        text="Pure text paragraph.",
        contextualized_text="Pure text paragraph.",
        metadata=ChunkMetadata(source_file="DATA/game/guide.pdf"),
    )
    text_payload = text_only.to_vector_payload("doc-txt")
    assert "table_summary" not in text_payload
    assert "image_summary" not in text_payload


