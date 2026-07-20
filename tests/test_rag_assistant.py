from types import SimpleNamespace

import pytest

import src.rag_assistant as rag_assistant


# ---------------------------------------------------------
# Test doubles
# ---------------------------------------------------------

class FakeOllamaClient:
    """Return a predictable local-LLM response."""

    def __init__(self) -> None:
        self.request = None

    def chat(self, **kwargs):
        self.request = kwargs

        return SimpleNamespace(
            message=SimpleNamespace(
                content=(
                    "The reporting manager must approve "
                    "planned leave."
                )
            )
        )


class FailingOllamaClient:
    """Simulate an unavailable Ollama service."""

    def chat(self, **kwargs):
        raise ConnectionError(
            "Failed to connect to Ollama."
        )


class EmptyResponseClient:
    """Simulate an empty model response."""

    def chat(self, **kwargs):
        return SimpleNamespace(
            message=SimpleNamespace(
                content=""
            )
        )


# ---------------------------------------------------------
# Reusable test policy
# ---------------------------------------------------------

LEAVE_POLICY = {
    "source": "HR Leave Policy",
    "text": (
        "The reporting manager must approve "
        "planned leave requests."
    ),
}


# ---------------------------------------------------------
# Tests
# ---------------------------------------------------------

def test_build_prompt_contains_question_context_and_source() -> None:
    prompt = rag_assistant.build_user_prompt(
        question="Who approves leave?",
        context=LEAVE_POLICY["text"],
        source=LEAVE_POLICY["source"],
    )

    assert "Who approves leave?" in prompt
    assert LEAVE_POLICY["text"] in prompt
    assert "HR Leave Policy" in prompt


def test_supported_question_uses_local_llm(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        rag_assistant,
        "retrieve_policy",
        lambda question: (
            LEAVE_POLICY,
            0.72,
        ),
    )

    fake_client = FakeOllamaClient()

    result = rag_assistant.answer_question(
        "Who approves planned leave?",
        client=fake_client,
    )

    assert result["supported"] is True

    assert result["answer"] == (
        "The reporting manager must approve "
        "planned leave."
    )

    assert result["source"] == "HR Leave Policy"
    assert result["score"] == 0.72
    assert result["generation_mode"] == "local-llm"
    assert result["warning"] is None


def test_context_is_sent_to_ollama(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        rag_assistant,
        "retrieve_policy",
        lambda question: (
            LEAVE_POLICY,
            0.72,
        ),
    )

    fake_client = FakeOllamaClient()

    rag_assistant.answer_question(
        "Who approves planned leave?",
        client=fake_client,
    )

    messages = fake_client.request["messages"]

    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"

    assert (
        LEAVE_POLICY["text"]
        in messages[1]["content"]
    )


def test_unsupported_question_does_not_call_llm(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        rag_assistant,
        "retrieve_policy",
        lambda question: (
            None,
            0.12,
        ),
    )

    result = rag_assistant.answer_question(
        "How do I cook pasta?",
        client=FailingOllamaClient(),
    )

    assert result["supported"] is False
    assert result["source"] is None
    assert result["generation_mode"] == "not-used"


def test_ollama_failure_returns_extractive_fallback(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        rag_assistant,
        "retrieve_policy",
        lambda question: (
            LEAVE_POLICY,
            0.72,
        ),
    )

    result = rag_assistant.answer_question(
        "Who approves planned leave?",
        client=FailingOllamaClient(),
    )

    assert result["supported"] is True
    assert result["answer"] == LEAVE_POLICY["text"]

    assert (
        result["generation_mode"]
        == "extractive-fallback"
    )

    assert result["warning"] is not None


def test_empty_llm_response_returns_fallback(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        rag_assistant,
        "retrieve_policy",
        lambda question: (
            LEAVE_POLICY,
            0.72,
        ),
    )

    result = rag_assistant.answer_question(
        "Who approves planned leave?",
        client=EmptyResponseClient(),
    )

    assert result["answer"] == LEAVE_POLICY["text"]

    assert (
        result["generation_mode"]
        == "extractive-fallback"
    )


def test_empty_question_raises_error() -> None:
    with pytest.raises(
        ValueError,
        match="Question cannot be empty",
    ):
        rag_assistant.answer_question("   ")