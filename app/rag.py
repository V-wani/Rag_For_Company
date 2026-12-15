"""High-level RAG pipeline for RAGFlow AI using local Ollama."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from app.config import settings
from app.graph import build_rag_graph, build_retrieval_query, filter_relevant_matches
from app.guardrails import (
    BLOCKED_OUTPUT_MESSAGE,
    check_output,
    contains_sensitive_output,
    format_context_chunks,
    validate_question,
)
from app.memory import get_or_create_session, load_history, save_turn
from app.observability import (
    SpanKind,
    observe,
    start_as_current_generation,
    start_as_current_span,
)
from app.services.ollama_service import OllamaService, get_ollama_service
from app.vector import PineconeVectorStore, get_vector_store


@dataclass(frozen=True)
class RAGAnswer:
    """Complete RAG query result including retrieved sources and session metadata."""

    session_id: str
    question: str
    answer: str
    model: str
    sources: list[dict[str, Any]]
    status: str = "answered"
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


def _simplify_sources(matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "index": idx,
            "id": m["id"],
            "document_id": m.get("document_id", ""),
            "filename": m.get("filename", ""),
            "chunk_index": m.get("chunk_index"),
            "score": round(float(m.get("score", 0.0)), 4),
            "snippet": str(m.get("text", ""))[:240],
        }
        for idx, m in enumerate(matches, start=1)
    ]


class RAGPipeline:
    """Orchestrates end-to-end RAG queries with sync and streaming support."""

    def __init__(
        self,
        *,
        ollama_service: OllamaService | None = None,
        vector_store: PineconeVectorStore | None = None,
    ) -> None:
        self.ollama = ollama_service or get_ollama_service()
        self.vectors = vector_store or get_vector_store()
        self._graph = build_rag_graph(
            ollama_service=self.ollama,
            vector_store=self.vectors,
        )

    @observe(name="rag_answer", kind=SpanKind.CHAIN)
    def answer_question(
        self,
        question: str,
        *,
        session_id: str | None = None,
        top_k: int | None = None,
        namespace: str = "",
        temperature: float | None = None,
        num_predict: int | None = None,
        persist_history: bool = True,
    ) -> RAGAnswer:
        """Run the full RAG pipeline and return the grounded answer and sources."""
        cleaned_question = validate_question(question)
        active_session_id = get_or_create_session(session_id)
        history = load_history(active_session_id) if persist_history else []

        final_state = self._graph.invoke(
            {
                "question": cleaned_question,
                "history": history,
                "top_k": top_k or settings.TOP_K,
                "namespace": namespace,
                "temperature": temperature,
                "num_predict": num_predict,
            }
        )

        sources = _simplify_sources(final_state.get("matches", []))
        answer_text = str(final_state["answer"])
        model_used = str(final_state.get("model", self.ollama.chat_model))
        status = str(final_state.get("status", "answered"))

        if persist_history:
            save_turn(
                session_id=active_session_id,
                question=cleaned_question,
                answer=answer_text,
                sources=sources,
                model=model_used,
            )

        return RAGAnswer(
            session_id=active_session_id,
            question=cleaned_question,
            answer=answer_text,
            model=model_used,
            sources=sources,
            status=status,
            prompt_tokens=final_state.get("prompt_tokens"),
            completion_tokens=final_state.get("completion_tokens"),
        )

    def stream_answer(
        self,
        question: str,
        *,
        session_id: str | None = None,
        top_k: int | None = None,
        namespace: str = "",
        temperature: float | None = None,
        num_predict: int | None = None,
        persist_history: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Retrieve relevant context and stream grounded tokens from Ollama qwen2.5:3b."""
        cleaned_question = validate_question(question)
        active_session_id = get_or_create_session(session_id)
        history = load_history(active_session_id) if persist_history else []
        k = top_k or settings.TOP_K
        retrieval_query = build_retrieval_query(cleaned_question, history)

        with start_as_current_span(
            "rag_stream_answer",
            kind=SpanKind.CHAIN,
            input=cleaned_question,
        ) as root_span:
            with start_as_current_span(
                "pinecone_retrieve",
                kind=SpanKind.RETRIEVER,
                input=retrieval_query,
                data_source_id=self.vectors.index_name,
                top_k=k,
            ) as ret_span:
                query_embedding = self.ollama.embed_text(retrieval_query)
                raw_matches = self.vectors.query_similar(
                    query_embedding,
                    top_k=k,
                    namespace=namespace,
                )
                matches = filter_relevant_matches(raw_matches)
                ret_span.set_retrieved_documents(
                    [{"id": m["id"], "score": m["score"]} for m in matches]
                )
                context_chunks = format_context_chunks(matches)

            sources = _simplify_sources(matches)
            yield {
                "type": "sources",
                "session_id": active_session_id,
                "sources": sources,
            }

            if not context_chunks:
                fallback = "I could not find supporting evidence in your uploaded documents."
                yield {"type": "token", "content": fallback}
                if persist_history:
                    save_turn(
                        session_id=active_session_id,
                        question=cleaned_question,
                        answer=fallback,
                        sources=[],
                        model=self.ollama.chat_model,
                    )
                root_span.set_output({"answer_length": len(fallback), "sources": 0})
                yield {
                    "type": "done",
                    "session_id": active_session_id,
                    "model": self.ollama.chat_model,
                    "sources": [],
                }
                return

            effective_temp = self.ollama.temperature if temperature is None else temperature
            effective_max = self.ollama.num_predict if num_predict is None else num_predict
            collected_parts: list[str] = []

            with start_as_current_generation(
                model=self.ollama.chat_model,
                provider="ollama",
                input=self.ollama.build_messages(
                    question=cleaned_question,
                    context=context_chunks,
                    history=history,
                ),
                model_parameters={
                    "temperature": effective_temp,
                    "max_tokens": effective_max,
                    "stream": True,
                },
            ) as gen:
                blocked_by_guardrail = False
                for token in self.ollama.chat_stream(
                    question=cleaned_question,
                    context=context_chunks,
                    history=history,
                    temperature=temperature,
                    num_predict=num_predict,
                ):
                    gen.record_first_token()
                    collected_parts.append(token)
                    if contains_sensitive_output("".join(collected_parts)):
                        blocked_by_guardrail = True
                        yield {"type": "replace", "content": BLOCKED_OUTPUT_MESSAGE}
                        break
                    yield {"type": "token", "content": token}

                raw_answer = "".join(collected_parts).strip()
                full_answer = (
                    BLOCKED_OUTPUT_MESSAGE if blocked_by_guardrail else check_output(raw_answer)
                )
                gen.set_response_model(self.ollama.chat_model)
                gen.set_output(full_answer)

            if persist_history:
                save_turn(
                    session_id=active_session_id,
                    question=cleaned_question,
                    answer=full_answer,
                    sources=sources,
                    model=self.ollama.chat_model,
                )

            root_span.set_output({"answer_length": len(full_answer), "sources": len(sources)})
            yield {
                "type": "done",
                "session_id": active_session_id,
                "model": self.ollama.chat_model,
                "sources": sources,
            }
