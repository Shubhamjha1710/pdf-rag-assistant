"""Streamlit interface for asking questions about a PDF."""

import hashlib
import os
from pathlib import Path

from dotenv import load_dotenv
from google.genai.errors import APIError as GeminiAPIError
from openai import OpenAIError
from pypdf.errors import PdfReadError
import streamlit as st

from pdf_rag_assistant.llm import GeminiProvider
from pdf_rag_assistant.pipeline import PDFIndex, PDFQuestionAnswerer


load_dotenv(Path(__file__).resolve().parent / ".env")

st.set_page_config(page_title="PDF RAG Assistant", page_icon="📄", layout="centered")
st.title("PDF RAG Assistant")
st.write("Upload a PDF and ask questions answered from its contents.")

api_key = os.getenv("GEMINI_API_KEY")
uploaded_file = st.file_uploader("Choose a text-based PDF", type=["pdf"])

if "pdf_index" not in st.session_state:
    st.session_state.pdf_index = None
if "pdf_digest" not in st.session_state:
    st.session_state.pdf_digest = None
if "messages" not in st.session_state:
    st.session_state.messages = []

current_digest = (
    hashlib.sha256(uploaded_file.getvalue()).hexdigest() if uploaded_file else None
)
if current_digest != st.session_state.pdf_digest:
    st.session_state.pdf_index = None
    st.session_state.pdf_digest = current_digest
    st.session_state.messages = []

if uploaded_file:
    st.caption(f"Selected: {uploaded_file.name}")
    if st.button("Process PDF", type="primary", disabled=not api_key):
        try:
            provider = GeminiProvider(api_key)
            with st.spinner("Extracting and indexing PDF text..."):
                st.session_state.pdf_index = PDFQuestionAnswerer(provider).index_pdf(
                    uploaded_file.getvalue()
                )
            st.session_state.messages = []
            st.success(
                f"PDF indexed: {len(st.session_state.pdf_index.chunks)} text chunks."
            )
        except (
            GeminiAPIError,
            OpenAIError,
            PdfReadError,
            ValueError,
            RuntimeError,
        ) as exc:
            st.session_state.pdf_index = None
            st.error(f"Could not process this PDF: {exc}")

if not api_key:
    st.info("Add GEMINI_API_KEY to the project's .env file to process a PDF.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved PDF passages"):
                for source in message["sources"]:
                    st.markdown(f"**Page {source.page_number}**")
                    st.write(source.text)

if st.session_state.pdf_index:
    question = st.chat_input("Ask a question about the PDF")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        try:
            answerer = PDFQuestionAnswerer(GeminiProvider(api_key))
            result = answerer.answer(st.session_state.pdf_index, question)
            answer_message = {
                "role": "assistant",
                "content": result.answer,
                "sources": result.sources,
            }
            st.session_state.messages.append(answer_message)
            with st.chat_message("assistant"):
                st.markdown(result.answer)
                if result.sources:
                    with st.expander("Retrieved PDF passages"):
                        for source in result.sources:
                            st.markdown(f"**Page {source.page_number}**")
                            st.write(source.text)
        except (GeminiAPIError, OpenAIError, ValueError, RuntimeError) as exc:
            st.error(f"Could not generate an answer: {exc}")
else:
    st.caption("Process a PDF to start asking questions.")
