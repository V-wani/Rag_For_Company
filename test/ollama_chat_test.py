"""Test 3: Verify Ollama qwen2.5:3b chat generation, context injection, streaming, and error handling."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services.ollama_service import OllamaModelNotFoundError, OllamaService


def run_chat_tests() -> None:
    service = OllamaService()

    # 1. Basic prompt
    basic = service.chat("Reply with one short sentence defining Retrieval-Augmented Generation.")
    assert isinstance(basic, str) and len(basic.strip()) > 0, "Empty chat response"
    print("Basic chat response:", basic)

    # 2. Context-grounded prompt
    context = [
        "Aurora Tech Employee Handbook Section 4: The internal travel reimbursement code is AURORA-TRV-2026."
    ]
    grounded = service.chat(
        "What is the internal travel reimbursement code in the Aurora Tech handbook?",
        context=context,
        temperature=0.0,
        num_predict=128,
    )
    assert "AURORA-TRV-2026" in grounded, (
        f"Expected context code 'AURORA-TRV-2026' in response, got: {grounded}"
    )
    print("Context-grounded response:", grounded)

    # 3. Streaming response
    chunks = list(
        service.chat_stream(
            "What is the travel reimbursement code?",
            context=context,
            temperature=0.0,
            num_predict=128,
        )
    )
    streamed_text = "".join(chunks).strip()
    assert len(chunks) >= 1 and "AURORA-TRV-2026" in streamed_text, (
        f"Streaming response failed or missed context: {streamed_text}"
    )
    print(f"Streaming passed ({len(chunks)} chunks):", streamed_text)

    # 4. Invalid input and missing model handling
    try:
        service.chat("   ")
        raise AssertionError("Expected ValueError for empty question")
    except ValueError:
        pass

    missing_service = OllamaService(chat_model="nonexistent-chat-model:latest")
    try:
        missing_service.chat("Hello")
        raise AssertionError("Expected OllamaModelNotFoundError for missing chat model")
    except OllamaModelNotFoundError as exc:
        print("Missing chat model error handled properly:", exc)

    print("ALL OLLAMA CHAT TESTS PASSED!")


if __name__ == "__main__":
    run_chat_tests()
