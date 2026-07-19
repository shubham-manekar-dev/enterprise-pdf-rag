from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable


# The minimum similarity required before we trust a retrieved policy.
MINIMUM_SUPPORTED_SCORE = 0.15


@dataclass(frozen=True)
class PolicyDocument:
    """A small piece of enterprise knowledge and its source."""

    source: str
    text: str


@dataclass(frozen=True)
class SearchResult:
    """The best matching policy document and its similarity score."""

    document: PolicyDocument
    score: float


@dataclass(frozen=True)
class Answer:
    """The final answer returned to the user."""

    supported: bool
    text: str
    source: str | None
    score: float


# ------------------------------------------------------------------
# Mini enterprise knowledge base
# ------------------------------------------------------------------

POLICIES: tuple[PolicyDocument, ...] = (
    PolicyDocument(
        source="HR Leave Policy",
        text=(
            "Employees must submit planned leave requests through the HR portal "
            "at least three working days in advance. The employee's reporting "
            "manager must approve the request before leave begins."
        ),
    ),
    PolicyDocument(
        source="Corporate Password Standard",
        text=(
            "Passwords must contain at least twelve characters and include "
            "uppercase, lowercase, a number, and a special character. Employees "
            "must not share passwords or reuse corporate passwords on personal "
            "websites."
        ),
    ),
    PolicyDocument(
        source="Business Expense Policy",
        text=(
            "Employees must submit travel and business expense claims within "
            "thirty days of purchase. Claims require itemized receipts and "
            "approval from the employee's project manager."
        ),
    ),
    PolicyDocument(
        source="Remote Work Policy",
        text=(
            "Employees may work remotely up to two days per week when approved "
            "by their reporting manager. Confidential company information must "
            "be accessed only through the corporate VPN."
        ),
    ),
    PolicyDocument(
        source="Information Security Incident Policy",
        text=(
            "Security incidents, suspicious emails, lost devices, and possible "
            "data breaches must be reported immediately to the Information "
            "Security team using the security incident portal."
        ),
    ),
)


# Common words that normally do not help us identify a topic.
STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "before",
    "by",
    "can",
    "do",
    "does",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "must",
    "of",
    "on",
    "or",
    "should",
    "the",
    "their",
    "to",
    "up",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


# Convert common phrases into consistent searchable terms.
PHRASE_REPLACEMENTS = {
    "work from home": "remote",
    "working from home": "remote",
    "time off": "leave",
    "information security": "security",
}


# This is a small learning-only synonym map.
#
# A real embedding model will replace this manual mapping in v0.2.
SYNONYMS = {
    "vacation": "leave",
    "holiday": "leave",
    "absence": "leave",
    "approved": "approve",
    "approves": "approve",
    "approval": "approve",
    "authorized": "approve",
    "authorised": "approve",
    "authorization": "approve",
    "boss": "manager",
    "supervisor": "manager",
    "lead": "manager",
    "expenses": "expense",
    "cost": "expense",
    "costs": "expense",
    "spend": "expense",
    "spending": "expense",
    "reimburse": "expense",
    "reimbursement": "expense",
    "claims": "expense",
    "claim": "expense",
    "receipts": "receipt",
    "invoice": "receipt",
    "invoices": "receipt",
    "remotely": "remote",
    "telecommute": "remote",
    "phishing": "incident",
    "breaches": "incident",
    "breach": "incident",
    "incidents": "incident",
    "emails": "email",
    "devices": "device",
    "passwords": "password",
    "requests": "request",
    "employees": "employee",
    "reported": "report",
}


def normalize_phrases(text: str) -> str:
    """
    Replace common phrases with a consistent business term.

    Example:
        "Can I work from home?" becomes similar to "remote work".
    """

    normalized = text.lower()

    for phrase, replacement in PHRASE_REPLACEMENTS.items():
        normalized = normalized.replace(phrase, replacement)

    return normalized


def tokenize(text: str) -> list[str]:
    """
    Convert text into normalized searchable words.

    Processing performed:
    1. Convert to lowercase.
    2. Normalize common phrases.
    3. Extract words.
    4. Remove common stop words.
    5. Normalize selected synonyms.
    """

    words = re.findall(r"[a-z0-9]+", normalize_phrases(text))

    return [
        SYNONYMS.get(word, word)
        for word in words
        if word not in STOP_WORDS and len(word) > 1
    ]


def build_idf(
    documents: Iterable[PolicyDocument],
) -> dict[str, float]:
    """
    Calculate how informative each word is.

    A word found in every policy is less useful.

    A word found in only one policy is more useful.

    This is a simplified IDF:
        Inverse Document Frequency
    """

    document_list = list(documents)

    token_sets = [
        set(tokenize(document.text))
        for document in document_list
    ]

    all_terms = set().union(*token_sets)
    document_count = len(document_list)

    return {
        term: (
            math.log(
                (document_count + 1)
                / (
                    sum(
                        term in document_tokens
                        for document_tokens in token_sets
                    )
                    + 1
                )
            )
            + 1
        )
        for term in all_terms
    }


def vectorize(
    text: str,
    idf: dict[str, float],
) -> dict[str, float]:
    """
    Convert text into a simple numeric TF-IDF-style vector.

    TF means Term Frequency:
        How often a word occurs.

    IDF means Inverse Document Frequency:
        How useful or unique that word is.
    """

    term_counts = Counter(tokenize(text))

    return {
        term: count * idf.get(term, 1.0)
        for term, count in term_counts.items()
    }


def cosine_similarity(
    first_vector: dict[str, float],
    second_vector: dict[str, float],
) -> float:
    """
    Compare two numeric vectors.

    Result:
        1.0 means highly similar.
        0.0 means no useful similarity.
    """

    shared_terms = set(first_vector) & set(second_vector)

    dot_product = sum(
        first_vector[term] * second_vector[term]
        for term in shared_terms
    )

    first_magnitude = math.sqrt(
        sum(
            value * value
            for value in first_vector.values()
        )
    )

    second_magnitude = math.sqrt(
        sum(
            value * value
            for value in second_vector.values()
        )
    )

    if first_magnitude == 0 or second_magnitude == 0:
        return 0.0

    return dot_product / (
        first_magnitude * second_magnitude
    )


def retrieve_policy(
    question: str,
    documents: Iterable[PolicyDocument] = POLICIES,
    min_score: float = MINIMUM_SUPPORTED_SCORE,
) -> SearchResult | None:
    """
    Return the most relevant policy.

    The result is returned only when its score passes
    the required confidence threshold.
    """

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    document_list = list(documents)

    if not document_list:
        raise ValueError(
            "At least one policy document is required."
        )

    idf = build_idf(document_list)
    question_vector = vectorize(question, idf)

    scored_results = [
        SearchResult(
            document=document,
            score=cosine_similarity(
                question_vector,
                vectorize(document.text, idf),
            ),
        )
        for document in document_list
    ]

    best_result = max(
        scored_results,
        key=lambda result: result.score,
    )

    if best_result.score < min_score:
        return None

    return best_result


def answer_question(question: str) -> Answer:
    """
    Produce a grounded answer.

    In v0.1, the answer is extractive:
    we return the supporting policy text directly.

    A local LLM will generate a summarized answer in v0.3.
    """

    result = retrieve_policy(question)

    if result is None:
        return Answer(
            supported=False,
            text=(
                "I could not find enough evidence in the "
                "available company policies to answer that "
                "question."
            ),
            source=None,
            score=0.0,
        )

    return Answer(
        supported=True,
        text=result.document.text,
        source=result.document.source,
        score=result.score,
    )


def confidence_label(score: float) -> str:
    """Convert a numeric score into a readable label."""

    if score >= 0.45:
        return "High"

    if score >= 0.25:
        return "Medium"

    return "Low"


def run_cli() -> None:
    """Run the interactive command-line application."""

    print("=" * 64)
    print(
        "Enterprise Knowledge Assistant "
        "— v0.1 Mini Retriever"
    )
    print(
        "Type a company-policy question, "
        "or type 'exit' to stop."
    )
    print("=" * 64)

    while True:
        question = input("\nAsk a question: ").strip()

        if question.lower() == "exit":
            print("Goodbye.")
            break

        if not question:
            print("Error: Please enter a question.")
            continue

        answer = answer_question(question)

        print("\nGrounded answer:")
        print(answer.text)

        if answer.supported:
            print(f"\nSource: {answer.source}")
            print(
                "Confidence: "
                f"{confidence_label(answer.score)} "
                f"({answer.score:.3f})"
            )
        else:
            print("\nSource: No supporting policy found")


if __name__ == "__main__":
    run_cli()