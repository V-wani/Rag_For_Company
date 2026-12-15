"""LangGraph RAG workflow for RAGFlow AI using local Ollama."""

from __future__ import annotations

import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.guardrails import check_output, format_context_chunks, validate_question
from app.observability import (
    SpanKind,
    start_as_current_generation,
    start_as_current_span,
    trace,
)
from app.services.ollama_service import OllamaService, get_ollama_service
from app.vector import PineconeVectorStore, get_vector_store

_FOLLOWUP_PATTERN = re.compile(
    r"\b(?:it|that|this|they|them|those|these|more|else|same|above|previous|clarify|expand)\b",
    re.I,
)


def build_retrieval_query(question: str, history: list[dict[str, str]] | None = None) -> str:
    """Expand short or referential follow-ups with the prior user turn without diluting standalone queries."""
    prior_questions = [m["content"] for m in (history or []) if m.get("role") == "user"]
    if not prior_questions:
        return question
    if len(question.split()) <= 3 or _FOLLOWUP_PATTERN.search(question):
        return f"{prior_questions[-1]}\nFollow-up: {question}"
    return question


def filter_relevant_matches(matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter Pinecone matches by MIN_RELEVANCE and deduplicate repeated text snippets."""
    min_score = settings.MIN_RELEVANCE
    seen_texts: set[str] = set()
    filtered: list[dict[str, Any]] = []
    for match in matches:
        score = float(match.get("score", 0.0))
        if score < min_score:
            continue
        text = str(match.get("text") or match.get("metadata", {}).get("text", "")).strip()
        if not text or text in seen_texts:
            continue
        seen_texts.add(text)
        filtered.append(match)
    return filtered


class RAGState(TypedDict, total=False):
    """State passed across LangGraph RAG nodes."""

    question: str
    history: list[dict[str, str]]
    top_k: int
    namespace: str
    temperature: float | None
    num_predict: int | None
    query_embedding: list[float]
    matches: list[dict[str, Any]]
    context_chunks: list[str]
    answer: str
    status: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None


def build_rag_graph(
    *,
    ollama_service: OllamaService | None = None,
    vector_store: PineconeVectorStore | None = None,
):
    """Build and compile the 5-node RAGFlow AI workflow (guard -> retrieve -> generate/no_evidence -> validate)."""
    ollama = ollama_service or get_ollama_service()
    vectors = vector_store or get_vector_store()

    @trace("guard")
    def guard_node(state: RAGState) -> RAGState:
        return {"question": validate_question(state["question"])}

    @trace("retrieve")
    def retrieve_node(state: RAGState) -> RAGState:
        question = state["question"]
        history = state.get("history", [])
        top_k = state.get("top_k", settings.TOP_K)
        namespace = state.get("namespace", "")
        query = build_retrieval_query(question, history)

        with start_as_current_span(
            "pinecone_retrieve",
            kind=SpanKind.RETRIEVER,
            input=query,
            data_source_id=vectors.index_name,
            top_k=top_k,
        ) as span:
            query_embedding = ollama.embed_text(query)
            raw_matches = vectors.query_similar(
                query_embedding,
                top_k=top_k,
                namespace=namespace,
            )
            matches = filter_relevant_matches(raw_matches)
            span.set_retrieved_documents(
                [{"id": m["id"], "score": m["score"]} for m in matches]
            )
            context_chunks = format_context_chunks(matches)
            span.set_output({"match_count": len(matches)})

        return {
            "query_embedding": query_embedding,
            "matches": matches,
            "context_chunks": context_chunks,
        }

    def route_node(state: RAGState) -> str:
        return "generate" if state.get("context_chunks") else "no_evidence"

    @trace("no_evidence")
    def no_evidence_node(_state: RAGState) -> RAGState:
        return {
            "answer": "I could not find supporting evidence in your uploaded documents.",
            "status": "no_evidence",
            "model": ollama.chat_model,
        }

    @trace("generate")
    def generate_node(state: RAGState) -> RAGState:
        question = state["question"]
        context_chunks = state.get("context_chunks", [])
        history = state.get("history", [])
        temperature = state.get("temperature")
        num_predict = state.get("num_predict")

        effective_temp = ollama.temperature if temperature is None else temperature
        effective_max = ollama.num_predict if num_predict is None else num_predict

        with start_as_current_generation(
            model=ollama.chat_model,
            provider="ollama",
            input=ollama.build_messages(
                question=question,
                context=context_chunks,
                history=history,
            ),
            model_parameters={
                "temperature": effective_temp,
                "max_tokens": effective_max,
            },
        ) as gen:
            result = ollama.chat_with_metadata(
                question=question,
                context=context_chunks,
                history=history,
                temperature=temperature,
                num_predict=num_predict,
            )
            gen.set_response_model(result.model)
            gen.set_output(result.content)
            if result.prompt_tokens is not None or result.completion_tokens is not None:
                gen.set_usage(
                    input_tokens=result.prompt_tokens,
                    output_tokens=result.completion_tokens,
                )
            if result.done_reason:
                gen.set_finish_reasons(result.done_reason)

        return {
            "answer": result.content,
            "status": "answered",
            "model": result.model,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
        }

    @trace("validate")
    def validate_node(state: RAGState) -> RAGState:
        return {"answer": check_output(state.get("answer", ""))}

    workflow = StateGraph(RAGState)
    workflow.add_node("guard", guard_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("no_evidence", no_evidence_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("validate", validate_node)

    workflow.add_edge(START, "guard")
    workflow.add_edge("guard", "retrieve")
    workflow.add_conditional_edges(
        "retrieve",
        route_node,
        {"generate": "generate", "no_evidence": "no_evidence"},
    )
    workflow.add_edge("generate", "validate")
    workflow.add_edge("validate", END)
    workflow.add_edge("no_evidence", END)
    return workflow.compile()
