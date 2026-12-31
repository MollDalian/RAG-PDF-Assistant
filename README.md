# RAG PDF Assistant

[![CI](https://github.com/MollDalian/RAG-PDF-Assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/MollDalian/RAG-PDF-Assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
[![Typed: mypy strict](https://img.shields.io/badge/typed-mypy%20strict-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A Retrieval-Augmented Generation (RAG) assistant that answers questions about a PDF and
shows the passages it used. Built with LangChain, Chroma and Gradio. It runs on IBM
watsonx, or fully locally with [Ollama](https://ollama.com).

![A question about the sample PDF, answered with page references](images/answer.png)

The scenario: Quest Analytics, a fictional research organisation, wants to get answers
from large volumes of scientific literature without reading every paper in full.

This was the final project of the IBM/Coursera course *Project: Generative AI Applications
with RAG and LangChain*. It goes beyond the course lab with source references, a local model
option, type hints, tests and CI.

## Features

- **Answers with sources:** each answer lists the retrieved passages and their page numbers.
- **Two providers:** watsonx in the cloud, or Ollama on your own machine without an API key.
- **Embeds each PDF once:** follow-up questions reuse the index, and every document has its
  own collection, so answers never mix two files.
- **Clear errors** for a missing file, question or API key, and for PDFs without text.

<img src="images/dark.png" alt="The same interface in the dark theme" width="70%">

## How it works

```mermaid
flowchart LR
    PDF["PDF"] --> LOAD["Load pages"] --> SPLIT["Split into chunks"] --> EMBED["Embed"] --> DB[("Chroma")]
    Q["Question"] --> RET["Retrieve top 4 chunks"]
    DB --> RET --> LLM["LLM"] --> A["Answer + sources"]
```

| Step | Function in `qabot.py` | Uses |
| --- | --- | --- |
| Load | `load_document` | `PyPDFLoader` |
| Split | `split_documents` | `RecursiveCharacterTextSplitter`, 1000 characters with 100 overlap |
| Embed | `get_embeddings` | `WatsonxEmbeddings` or `OllamaEmbeddings` |
| Store | `build_vector_store` | `Chroma`, in memory |
| Retrieve | `build_retriever` | Similarity search, top 4 chunks |
| Answer | `answer_question` | `RetrievalQA` with `ChatWatsonx` or `ChatOllama` |

## Quick start

You need Python 3.11 or later.

```sh
git clone https://github.com/MollDalian/RAG-PDF-Assistant.git
cd RAG-PDF-Assistant
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Choose a provider in `.env`:

- **Ollama** (local, no API key): set `QA_PROVIDER=ollama` and download the models with
  `ollama pull llama3.2` and `ollama pull nomic-embed-text`.
- **watsonx** (default): set `WATSONX_API_KEY` and `WATSONX_PROJECT_ID`.

Then start the app and open <http://localhost:7860>:

```sh
python qabot.py
```

Click one of the examples to try it with the included
[sample PDF](examples/heron_study.pdf), a fictional study written for this project.

## Configuration

| Variable | Default |
| --- | --- |
| `QA_PROVIDER` | `watsonx` |
| `WATSONX_API_KEY` | |
| `WATSONX_PROJECT_ID` | `skills-network` (the course lab) |
| `WATSONX_URL` | `https://us-south.ml.cloud.ibm.com` |
| `WATSONX_LLM_MODEL` | `ibm/granite-4-h-small` |
| `WATSONX_EMBEDDING_MODEL` | `ibm/granite-embedding-278m-multilingual` |
| `OLLAMA_LLM_MODEL` | `llama3.2` |
| `OLLAMA_EMBEDDING_MODEL` | `nomic-embed-text` |

## Development

```sh
pip install -r requirements-dev.txt
ruff check . && ruff format --check .
mypy
pytest
```

The code is fully typed (mypy strict). The tests use fake models, so they need no API key
or Ollama, and they cover 100% of lines and branches. GitHub Actions runs every check on
Python 3.11 and 3.13.

## Limitations

- Scanned PDFs without a text layer are not supported; there is no OCR.
- The index lives in memory, so a PDF is embedded again after a restart.
- Each question stands alone: the bot does not remember earlier ones.
- The watsonx route is covered by unit tests with fakes, not by a run against the live
  service. The screenshots were made with Ollama.

## License

[MIT](LICENSE)
