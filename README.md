# PDF RAG Assistant

A Streamlit application that lets you ask questions about an uploaded PDF. It
extracts page text, indexes overlapping text chunks with Gemini embeddings, and
provides only the most relevant chunks to Gemini for answer generation. Answers
are instructed to cite PDF page numbers and to say when the document does not
support an answer.

## Requirements

- Python 3.10 or newer
- A Gemini API key

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your Gemini API key to .env
streamlit run app.py
```

Set `GEMINI_API_KEY` in `.env` before starting the app. Optionally set
`GEMINI_MODEL` to override the default chat model, `gemini-3.1-flash-lite`.
The app uses Google's `gemini-embedding-001` model for page-aware retrieval and
the Gemini OpenAI-compatible chat endpoint for grounded answers. The OpenAI
Python package is only the HTTP client for that Gemini-compatible endpoint; no
OpenAI API key or service is used. The `.env` file is ignored by git.

## Project structure

```text
app.py                  Streamlit UI and session state
pdf_rag_assistant/
  documents.py          PDF extraction and page-aware chunking
  llm.py                Gemini embedding and answer-generation clients
  pipeline.py           Indexing, retrieval, and grounded answers
  retrieval.py          Similarity ranking
tests/
  test_documents.py     PDF extraction and chunking tests
  test_retrieval.py     Ranking tests
```

The app sends extracted document text, questions, and API requests to Google
Gemini.
Uploaded files and indexes are kept in the current Streamlit session memory.

## Run tests

```bash
python -m unittest discover -s tests
```
