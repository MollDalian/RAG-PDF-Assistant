"""QA bot that answers questions about an uploaded PDF, using RAG with LangChain and watsonx.

Pipeline: load PDF -> split into chunks -> embed -> store in Chroma -> retrieve -> answer.
"""

import os
from functools import lru_cache
from uuid import uuid4

import gradio as gr
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain_ibm import ChatWatsonx, WatsonxEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# "watsonx" (default) or "ollama" to run on local models without an API key.
PROVIDER = os.getenv("QA_PROVIDER", "watsonx").strip().lower()

WATSONX_URL = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")
PROJECT_ID = os.getenv("WATSONX_PROJECT_ID", "skills-network")
LLM_MODEL_ID = os.getenv("WATSONX_LLM_MODEL", "ibm/granite-4-h-small")
EMBEDDING_MODEL_ID = os.getenv(
    "WATSONX_EMBEDDING_MODEL", "ibm/granite-embedding-278m-multilingual"
)

OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama3.2")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")


def require_watsonx_key():
    """Fail with a clear message when no watsonx credentials are set."""
    if not (os.getenv("WATSONX_API_KEY") or os.getenv("WATSONX_TOKEN")):
        raise ValueError(
            "No watsonx credentials found. Set WATSONX_API_KEY in .env, "
            "or set QA_PROVIDER=ollama to use local models."
        )


def get_llm():
    """Create the language model that writes the final answer."""
    if PROVIDER == "ollama":
        return ChatOllama(model=OLLAMA_LLM_MODEL, temperature=0.2, num_predict=512)
    require_watsonx_key()
    return ChatWatsonx(
        model_id=LLM_MODEL_ID,
        url=WATSONX_URL,
        project_id=PROJECT_ID,
        temperature=0.2,
        max_tokens=512,
    )


# Task 1: load the document
def document_loader(file_path):
    """Return one Document per PDF page."""
    return PyPDFLoader(file_path).load()


# Task 2: split the text
def text_splitter(documents):
    """Split pages into overlapping chunks that fit the embedding model's 512-token limit."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=100, length_function=len
    )
    return splitter.split_documents(documents)


# Task 3: embed the text
def watsonx_embedding():
    """Create the embedding model that turns text into vectors."""
    if PROVIDER == "ollama":
        return OllamaEmbeddings(model=OLLAMA_EMBEDDING_MODEL)
    require_watsonx_key()
    return WatsonxEmbeddings(
        model_id=EMBEDDING_MODEL_ID,
        url=WATSONX_URL,
        project_id=PROJECT_ID,
        params={"truncate_input_tokens": 512},
    )


# Task 4: store the vectors
def vector_database(chunks):
    """Embed the chunks and store them in an in-memory Chroma collection.

    Each document gets its own collection. With Chroma's default name, a second PDF
    would be added to the first one's collection and answers would mix the two.
    """
    return Chroma.from_documents(
        chunks, watsonx_embedding(), collection_name=f"doc-{uuid4().hex}"
    )


# Task 5: build the retriever
@lru_cache(maxsize=8)
def retriever(file_path):
    """Index a PDF and return a similarity-search retriever.

    Cached, so further questions about the same PDF don't embed it again.
    """
    chunks = text_splitter(document_loader(file_path))
    if not chunks:
        raise ValueError("No text found in this PDF. It may be a scan without a text layer.")
    return vector_database(chunks).as_retriever(search_kwargs={"k": 4})


# Task 6: answer questions
def retriever_qa(file_path, query):
    """Answer a question using the passages retrieved from the PDF."""
    if not file_path:
        raise gr.Error("Upload a PDF first.")
    if not query or not query.strip():
        raise gr.Error("Type a question first.")

    try:
        qa = RetrievalQA.from_chain_type(
            llm=get_llm(),
            chain_type="stuff",
            retriever=retriever(file_path),
            return_source_documents=False,
        )
        return qa.invoke({"query": query})["result"]
    except Exception as error:
        raise gr.Error(str(error)) from error


rag_application = gr.Interface(
    fn=retriever_qa,
    inputs=[
        gr.File(label="Upload PDF file", file_types=[".pdf"], type="filepath"),
        gr.Textbox(label="Question", lines=2, placeholder="Type your question here..."),
    ],
    outputs=gr.Textbox(label="Answer", lines=8),
    title="QA Bot: Ask Your PDF",
    description="Upload a PDF and ask a question. The bot answers from the document's content.",
    flagging_mode="never",
)


if __name__ == "__main__":
    rag_application.launch()
