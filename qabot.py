"""QA bot that answers questions about an uploaded PDF, using RAG with LangChain and watsonx.

Pipeline: load PDF -> split into chunks -> embed -> store in Chroma -> retrieve -> answer.
"""

import os
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import gradio as gr
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore, VectorStoreRetriever
from langchain_ibm import ChatWatsonx, WatsonxEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import SecretStr

load_dotenv()

# "watsonx" (default) or "ollama" to run on local models without an API key.
PROVIDER = os.getenv("QA_PROVIDER", "watsonx").strip().lower()

WATSONX_URL = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")
WATSONX_PROJECT_ID = os.getenv("WATSONX_PROJECT_ID", "skills-network")
WATSONX_LLM_MODEL = os.getenv("WATSONX_LLM_MODEL", "ibm/granite-4-h-small")
WATSONX_EMBEDDING_MODEL = os.getenv(
    "WATSONX_EMBEDDING_MODEL", "ibm/granite-embedding-278m-multilingual"
)

OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama3.2")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")

TEMPERATURE = 0.2
MAX_ANSWER_TOKENS = 512
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
RETRIEVED_CHUNKS = 4
SNIPPET_LENGTH = 160

EXAMPLE_PDF = Path(__file__).parent / "examples" / "heron_study.pdf"


def require_watsonx_key() -> None:
    """Fail with a clear message when no watsonx credentials are set."""
    if not (os.getenv("WATSONX_API_KEY") or os.getenv("WATSONX_TOKEN")):
        raise ValueError(
            "No watsonx credentials found. Set WATSONX_API_KEY in .env, "
            "or set QA_PROVIDER=ollama to use local models."
        )


def get_llm() -> BaseChatModel:
    """Create the language model that writes the final answer."""
    if PROVIDER == "ollama":
        return ChatOllama(
            model=OLLAMA_LLM_MODEL, temperature=TEMPERATURE, num_predict=MAX_ANSWER_TOKENS
        )
    require_watsonx_key()
    return ChatWatsonx(
        model_id=WATSONX_LLM_MODEL,
        url=SecretStr(WATSONX_URL),
        project_id=WATSONX_PROJECT_ID,
        temperature=TEMPERATURE,
        max_tokens=MAX_ANSWER_TOKENS,
    )


def get_embeddings() -> Embeddings:
    """Create the embedding model that turns text into vectors."""
    if PROVIDER == "ollama":
        return OllamaEmbeddings(model=OLLAMA_EMBEDDING_MODEL)
    require_watsonx_key()
    return WatsonxEmbeddings(
        model_id=WATSONX_EMBEDDING_MODEL,
        url=SecretStr(WATSONX_URL),
        project_id=WATSONX_PROJECT_ID,
        params={"truncate_input_tokens": 512},
    )


def load_document(file_path: str) -> list[Document]:
    """Return one Document per PDF page."""
    return PyPDFLoader(file_path).load()


def split_documents(documents: list[Document]) -> list[Document]:
    """Split pages into overlapping chunks that suit the embedding model's input limit."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_documents(documents)


def build_vector_store(chunks: list[Document]) -> VectorStore:
    """Embed the chunks and store them in an in-memory Chroma collection.

    Each document gets its own collection. With Chroma's default name, a second PDF
    would be added to the first one's collection and answers would mix the two.
    """
    return Chroma.from_documents(chunks, get_embeddings(), collection_name=f"doc-{uuid4().hex}")


@lru_cache(maxsize=8)
def build_retriever(file_path: str) -> VectorStoreRetriever:
    """Index a PDF and return a similarity-search retriever.

    Cached, so further questions about the same PDF don't embed it again.
    """
    chunks = split_documents(load_document(file_path))
    if not chunks:
        raise ValueError("No text found in this PDF. It may be a scan without a text layer.")
    return build_vector_store(chunks).as_retriever(search_kwargs={"k": RETRIEVED_CHUNKS})


def format_sources(documents: list[Document]) -> str:
    """List the retrieved passages with their page numbers, best match first."""
    lines = []
    for document in documents:
        text = " ".join(document.page_content.split())
        snippet = f"{text[:SNIPPET_LENGTH]}..." if len(text) > SNIPPET_LENGTH else text
        lines.append(f"Page {document.metadata['page'] + 1}: {snippet}")
    return "\n\n".join(lines)


def answer_question(file_path: str | None, question: str | None) -> tuple[str, str]:
    """Answer a question about the PDF and return the answer with its sources."""
    if not file_path:
        raise gr.Error("Upload a PDF first.")
    if not question or not question.strip():
        raise gr.Error("Type a question first.")

    try:
        chain = RetrievalQA.from_chain_type(
            llm=get_llm(),
            chain_type="stuff",
            retriever=build_retriever(file_path),
            return_source_documents=True,
        )
        result = chain.invoke({"query": question})
    except Exception as error:
        raise gr.Error(str(error)) from error
    return result["result"], format_sources(result["source_documents"])


def build_app() -> gr.Interface:
    """Create the web interface."""
    return gr.Interface(
        fn=answer_question,
        inputs=[
            gr.File(label="PDF file", file_types=[".pdf"], type="filepath"),
            gr.Textbox(label="Question", lines=2, placeholder="Type your question here..."),
        ],
        outputs=[
            gr.Textbox(label="Answer", lines=6, max_lines=20),
            gr.Textbox(label="Sources", lines=8, max_lines=20),
        ],
        examples=[
            [str(EXAMPLE_PDF), "How many participants completed the study?"],
            [str(EXAMPLE_PDF), "What were the main limitations?"],
        ],
        cache_examples=False,
        title="QA Bot: Ask Your PDF",
        description="Upload a PDF and ask a question. The bot answers from the document's content.",
        flagging_mode="never",
    )


if __name__ == "__main__":
    build_app().launch()
