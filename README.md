# QA Bot: Ask Your PDF

A Retrieval-Augmented Generation (RAG) assistant that answers questions about an uploaded PDF. Built with LangChain, watsonx, Chroma and Gradio.

## How it works

| Step | Function in `qabot.py` | Uses |
|---|---|---|
| 1. Load the PDF | `document_loader` | `PyPDFLoader` |
| 2. Split into chunks | `text_splitter` | `RecursiveCharacterTextSplitter` |
| 3. Embed the chunks | `watsonx_embedding` | `WatsonxEmbeddings` |
| 4. Store the vectors | `vector_database` | `Chroma` |
| 5. Find relevant chunks | `retriever` | `as_retriever()` |
| 6. Answer the question | `retriever_qa` | `RetrievalQA`, Gradio |

## Setup

Tested with Python 3.13. In PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Then choose a provider in `.env`:

- **watsonx** (default): set `WATSONX_API_KEY` and `WATSONX_PROJECT_ID`.
- **Ollama** (local, no API key): set `QA_PROVIDER=ollama`, then run `ollama pull llama3.2` and `ollama pull nomic-embed-text`.

## Run

```powershell
.venv\Scripts\python qabot.py
```

Open http://127.0.0.1:7860, upload a PDF and ask a question.

Scanned PDFs without a text layer are not supported.
