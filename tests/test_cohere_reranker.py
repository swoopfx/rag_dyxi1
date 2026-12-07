"""Unit tests for the `langchain_cohere.CohereRerank`-based service (`app.services.retreival.ranker`)."""

import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import cohere
from langchain_cohere import CohereRerank
from langchain_core.documents import Document

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.retreival.ranker import (
    CohereReranker,
    arerank_retrieval_hits,
    get_reranker,
    rerank_retrieval_hits,
)


def _mock_cohere_response(scored_pairs):
    results = [
        SimpleNamespace(index=idx, relevance_score=score)
        for idx, score in scored_pairs
    ]
    return SimpleNamespace(id="rerank-req-123", results=results)


def _make_mock_client(return_value=None):
    mock_client = MagicMock(spec=cohere.ClientV2)
    if return_value is not None:
        mock_client.rerank.return_value = return_value
    return mock_client


def test_subclass_and_validation_and_empty_inputs():
    mock_client = _make_mock_client()
    reranker = CohereReranker(client=mock_client)
    assert isinstance(reranker, CohereRerank)

    try:
        reranker.rerank(["doc 1"], "   ")
        assert False, "Expected ValueError for blank query"
    except ValueError as exc:
        assert "non-empty" in str(exc)

    assert reranker.rerank([], "tactile sensory play") == []
    assert reranker.rerank_hits([], "tactile sensory play") == []
    mock_client.rerank.assert_not_called()


def test_rerank_strings_min_score_and_max_tokens():
    docs = [
        "Irrelevant administrative note.",
        "Open-ended tactile process art supports emotional regulation for autistic children ages 2-6.",
        "Working memory visual schedules support ADHD classroom transitions.",
    ]
    mock_client = _make_mock_client(_mock_cohere_response([(1, 0.94), (2, 0.61), (0, 0.12)]))
    reranker = get_reranker(client=mock_client, top_n=3, max_tokens_per_doc=2048)

    results = reranker.rerank(
        docs,
        "tactile process art for autistic children",
        min_relevance_score=0.5,
    )

    assert len(results) == 2
    assert results[0] == {"index": 1, "relevance_score": 0.94}
    assert results[1] == {"index": 2, "relevance_score": 0.61}
    assert mock_client.rerank.call_args.kwargs["max_tokens_per_doc"] == 2048
    assert mock_client.rerank.call_args.kwargs["top_n"] == 3


def test_rerank_retrieval_hits_and_metadata_header_injection():
    hits = [
        {
            "hit_id": "id-0",
            "score": 0.72,
            "content_type": "text",
            "chunk_id": "notes.md#chunk_00000",
            "neurotypes": ["Dyslexia"],
            "prepended_metadata_header": "[Semantic Context | Domain Terminology: phonological awareness]",
            "formatted_context_for_llm": "### [PASSAGE] notes.md#chunk_00000\nPhonological decoding activities.",
        },
        {
            "hit_id": "id-1",
            "score": 0.68,
            "content_type": "table_summary",
            "table_id": "doc-1#table_000",
            "neurotypes": ["Autism", "Sensory Processing"],
            "age_band": "2-6",
            "prepended_metadata_header": "[Semantic Context | Headings: Sensory Options]",
            "intact_table_markdown": "| Activity | Support |\n|---|---|\n| Clay | Brush option |",
            "formatted_context_for_llm": "### [INTACT TABLE] doc-1#table_000\n| Activity | Support |\n|---|---|\n| Clay | Brush option |",
        },
    ]

    mock_client = _make_mock_client(_mock_cohere_response([(1, 0.95), (0, 0.42)]))
    reranked_hits = rerank_retrieval_hits(
        hits,
        "tactile accommodations table for autism",
        top_n=2,
        client=mock_client,
    )

    assert len(reranked_hits) == 2
    assert reranked_hits[0]["table_id"] == "doc-1#table_000"
    assert reranked_hits[0]["rerank_score"] == 0.95
    assert reranked_hits[0]["retrieval_score"] == 0.68
    assert reranked_hits[0]["rerank_rank"] == 1
    assert reranked_hits[0]["original_index"] == 1
    assert reranked_hits[0]["rerank_model_used"] == CohereReranker(client=mock_client).model
    assert "Brush option" in reranked_hits[0]["intact_table_markdown"]

    sent_docs = mock_client.rerank.call_args.kwargs["documents"]
    assert "[Semantic Context | Headings: Sensory Options]" in sent_docs[1]


def test_compress_documents_with_metadata_prefix():
    mock_client = _make_mock_client(_mock_cohere_response([(1, 0.95), (0, 0.42)]))
    reranker = CohereReranker(client=mock_client, top_n=2)

    lc_docs = [
        Document(page_content="Phonological decoding", metadata={"source": "a.md"}),
        Document(
            page_content="Tactile clay choice board",
            metadata={"source": "b.md", "neurotypes": ["Autism"]},
        ),
    ]
    compressed = reranker.compress_documents(lc_docs, "autism tactile")

    assert len(compressed) == 2
    assert compressed[0].metadata["source"] == "b.md"
    assert compressed[0].metadata["relevance_score"] == 0.95
    sent_docs = mock_client.rerank.call_args.kwargs["documents"]
    assert "[Neurotypes: Autism]" in sent_docs[1]


def test_async_rerank_hits_and_acompress_documents():
    async def _run():
        mock_client = _make_mock_client(_mock_cohere_response([(1, 0.91)]))
        hits = await arerank_retrieval_hits(
            [
                {"chunk_id": "a#0", "raw_text": "Unrelated"},
                {"image_id": "img#0", "raw_text": "Calm visual co-regulation card"},
            ],
            "co-regulation visual card",
            top_n=1,
            client=mock_client,
        )
        assert len(hits) == 1
        assert hits[0]["image_id"] == "img#0"
        assert hits[0]["rerank_rank"] == 1

        lc_res = await CohereReranker(client=mock_client, top_n=1).acompress_documents(
            [Document(page_content="Unrelated"), Document(page_content="Co-regulation card")],
            "co-regulation",
        )
        assert len(lc_res) == 1
        assert lc_res[0].page_content == "Co-regulation card"
        assert lc_res[0].metadata["relevance_score"] == 0.91

    asyncio.run(_run())
