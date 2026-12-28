"""PDF indexing and retrieval-augmented answer generation."""

from dataclasses import dataclass

from pdf_rag_assistant.documents import DocumentChunk, chunk_pages, extract_pdf_pages
from pdf_rag_assistant.llm import GeminiProvider
from pdf_rag_assistant.retrieval import rank_chunks

MINIMUM_SIMILARITY = 0.2
RETRIEVAL_LIMIT = 5


@dataclass
class PDFIndex:
    chunks: list[DocumentChunk]
    embeddings: list[list[float]]


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    sources: list[DocumentChunk]


class PDFQuestionAnswerer:
    def __init__(self, provider: GeminiProvider) -> None:
        self._provider = provider

    def index_pdf(self, pdf_bytes: bytes) -> PDFIndex:
        chunks = chunk_pages(extract_pdf_pages(pdf_bytes))
        embeddings = self._provider.embed_texts(
            [chunk.text for chunk in chunks],
            task_type="RETRIEVAL_DOCUMENT",
        )
        if len(embeddings) != len(chunks):
            raise RuntimeError("The embedding service returned an incomplete index.")
        return PDFIndex(chunks, embeddings)

    def answer(self, index: PDFIndex, question: str) -> AnswerResult:
        question = question.strip()
        if not question:
            raise ValueError("Enter a question about the uploaded PDF.")

        query_embedding = self._provider.embed_texts(
            [question],
            task_type="RETRIEVAL_QUERY",
        )[0]
        ranked = rank_chunks(
            index.chunks,
            index.embeddings,
            query_embedding,
            limit=RETRIEVAL_LIMIT,
        )
        relevant = [
            (chunk, score)
            for chunk, score in ranked
            if score >= MINIMUM_SIMILARITY
        ]
        if not relevant:
            return AnswerResult(
                "I could not find relevant information in the uploaded PDF to "
                "answer that question.",
                [],
            )

        passages = [
            f"[Source page {chunk.page_number}]\n{chunk.text}"
            for chunk, _score in relevant
        ]
        answer = self._provider.generate_answer(question, passages)
        return AnswerResult(answer, [chunk for chunk, _score in relevant])
