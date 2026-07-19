import pytest

from src.mini_retriever import (
    answer_question,
    confidence_label,
    retrieve_policy,
)


def test_supported_leave_question_returns_leave_policy() -> None:
    answer = answer_question(
        "Who approves vacation?"
    )

    assert answer.supported is True
    assert answer.source == "HR Leave Policy"
    assert answer.score >= 0.15


def test_paraphrased_remote_work_question_is_retrieved() -> None:
    answer = answer_question(
        "Can employees work from home?"
    )

    assert answer.supported is True
    assert answer.source == "Remote Work Policy"


def test_security_incident_question_returns_correct_source() -> None:
    answer = answer_question(
        "How should I report a phishing email?"
    )

    assert answer.supported is True
    assert (
        answer.source
        == "Information Security Incident Policy"
    )


def test_unsupported_question_is_safely_refused() -> None:
    answer = answer_question(
        "What food is available in the cafeteria?"
    )

    assert answer.supported is False
    assert answer.source is None

    assert (
        "could not find enough evidence"
        in answer.text.lower()
    )


def test_empty_question_raises_clear_error() -> None:
    with pytest.raises(
        ValueError,
        match="Question cannot be empty",
    ):
        answer_question("   ")


def test_confidence_threshold_can_reject_a_weak_match() -> None:
    result = retrieve_policy(
        "Who approves vacation?",
        min_score=0.99,
    )

    assert result is None


def test_confidence_label() -> None:
    assert confidence_label(0.60) == "High"
    assert confidence_label(0.30) == "Medium"
    assert confidence_label(0.10) == "Low"