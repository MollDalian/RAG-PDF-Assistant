"""Tests for the RAG pipeline. They use fake models, so no API key or Ollama is needed."""

import math
import re
import zlib
from pathlib import Path
from typing import Any

import gradio as gr
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import SimpleChatModel
from langchain_core.messages import BaseMessage
from langchain_ibm import ChatWatsonx, WatsonxEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings
from pypdf import PdfWriter

import qabot

EXAMPLE = str(qabot.EXAMPLE_PDF)


class WordEmbeddings(Embeddings):
    """Hash words into a fixed-size vector, so texts that share words are similar."""

    def __init__(self) -> None:
        self.document_calls = 0

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * 512
        for word in re.findall(r"\w{4,}", text.lower()):
            vector[zlib.crc32(word.encode()) % 512] = 1.0
        length = math.hypot(*vector) or 1.0
        return [value / length for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        return [self.embed_query(text) for text in texts]


class EchoModel(SimpleChatModel):
    """Return the prompt, so tests can see which context reached the model."""

    @property
    def _llm_type(self) -> str:
        return "echo"

    def _call(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> str:
        return "\n".join(str(message.content) for message in messages)


@pytest.fixture
def embeddings(monkeypatch: pytest.MonkeyPatch) -> WordEmbeddings:
    fake = WordEmbeddings()
    monkeypatch.setattr(qabot, "get_embeddings", lambda: fake)
    monkeypatch.setattr(qabot, "get_llm", EchoModel)
    qabot.build_retriever.cache_clear()
    return fake


@pytest.fixture
def blank_pdf(tmp_path: Path) -> str:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    path = tmp_path / "blank.pdf"
    writer.write(path)
    return str(path)


def test_loads_one_document_per_page() -> None:
    pages = qabot.load_document(EXAMPLE)
    assert [page.metadata["page"] for page in pages] == [0, 1, 2]


def test_chunks_stay_within_the_size_limit() -> None:
    chunks = qabot.split_documents([Document("word " * 1000, metadata={"page": 0})])
    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= qabot.CHUNK_SIZE for chunk in chunks)
    assert all(chunk.metadata == {"page": 0} for chunk in chunks)


@pytest.mark.usefixtures("embeddings")
def test_retrieved_context_reaches_the_model() -> None:
    question = "How many participants completed the study?"
    answer, sources = qabot.answer_question(EXAMPLE, question)
    assert question in answer
    assert "388 completed the study" in " ".join(answer.split())
    assert re.search(r"^Page \d: ", sources)


def test_same_pdf_is_embedded_once(embeddings: WordEmbeddings) -> None:
    qabot.answer_question(EXAMPLE, "Who took part?")
    qabot.answer_question(EXAMPLE, "What was measured?")
    assert embeddings.document_calls == 1


@pytest.mark.usefixtures("embeddings")
def test_documents_are_kept_apart() -> None:
    first = qabot.build_vector_store([Document("alpha report", metadata={"page": 0})])
    second = qabot.build_vector_store([Document("beta report", metadata={"page": 0})])
    assert [d.page_content for d in first.similarity_search("report")] == ["alpha report"]
    assert [d.page_content for d in second.similarity_search("report")] == ["beta report"]


def test_sources_show_page_numbers_and_shorten_long_text() -> None:
    sources = qabot.format_sources(
        [
            Document("short\ntext", metadata={"page": 0}),
            Document("x" * 500, metadata={"page": 4}),
        ]
    )
    assert sources == f"Page 1: short text\n\nPage 5: {'x' * qabot.SNIPPET_LENGTH}..."


@pytest.mark.parametrize(
    ("file_path", "question", "message"),
    [
        (None, "What is this?", "Upload a PDF"),
        (EXAMPLE, None, "Type a question"),
        (EXAMPLE, "   ", "Type a question"),
    ],
)
def test_missing_input_is_reported(
    file_path: str | None, question: str | None, message: str
) -> None:
    with pytest.raises(gr.Error, match=message):
        qabot.answer_question(file_path, question)


@pytest.mark.usefixtures("embeddings")
def test_pdf_without_text_is_reported(blank_pdf: str) -> None:
    with pytest.raises(gr.Error, match="No text found"):
        qabot.answer_question(blank_pdf, "What is this?")


def test_missing_watsonx_key_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qabot, "PROVIDER", "watsonx")
    monkeypatch.delenv("WATSONX_API_KEY", raising=False)
    monkeypatch.delenv("WATSONX_TOKEN", raising=False)
    with pytest.raises(ValueError, match="WATSONX_API_KEY"):
        qabot.get_llm()
    with pytest.raises(ValueError, match="WATSONX_API_KEY"):
        qabot.get_embeddings()


def test_ollama_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qabot, "PROVIDER", "ollama")
    assert isinstance(qabot.get_llm(), ChatOllama)
    assert isinstance(qabot.get_embeddings(), OllamaEmbeddings)


def test_watsonx_provider_uses_the_configured_models(monkeypatch: pytest.MonkeyPatch) -> None:
    created: dict[type, dict[str, Any]] = {}

    def record(cls: type) -> Any:
        return lambda **kwargs: created.setdefault(cls, kwargs)

    monkeypatch.setattr(qabot, "PROVIDER", "watsonx")
    monkeypatch.setenv("WATSONX_API_KEY", "test-key")
    monkeypatch.setattr(qabot, "ChatWatsonx", record(ChatWatsonx))
    monkeypatch.setattr(qabot, "WatsonxEmbeddings", record(WatsonxEmbeddings))
    qabot.get_llm()
    qabot.get_embeddings()
    assert created[ChatWatsonx]["model_id"] == qabot.WATSONX_LLM_MODEL
    assert created[WatsonxEmbeddings]["model_id"] == qabot.WATSONX_EMBEDDING_MODEL


def test_app_builds() -> None:
    assert isinstance(qabot.build_app(), gr.Interface)
