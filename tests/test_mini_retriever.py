import pytest

from src.mini_retriever import (
    answer_question,
    normalize_text,
    retrieve_policy,
)


def test_text_normalization() -> None:
    words = normalize_text(
        "Who approves my vacation?"
    )

    assert "approve" in words
    assert "leave" in words


def test_leave_question() -> None:
    result = answer_question(
        "Who approves vacation?"
    )

    assert result["supported"] is True
    assert result["source"] == "HR Leave Policy"


def test_remote_work_question() -> None:
    result = answer_question(
        "Can employees work from home?"
    )

    assert result["supported"] is True
    assert result["source"] == "Remote Work Policy"


def test_security_question() -> None:
    result = answer_question(
        "How should I report a phishing email?"
    )

    assert result["supported"] is True
    assert (
        result["source"]
        == "Security Incident Policy"
    )


def test_unsupported_question() -> None:
    result = answer_question(
        "What food is available in the cafeteria?"
    )

    assert result["supported"] is False
    assert result["source"] is None


def test_empty_question() -> None:
    with pytest.raises(
        ValueError,
        match="Question cannot be empty",
    ):
        retrieve_policy("   ")