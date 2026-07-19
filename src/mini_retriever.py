import re


# ---------------------------------------------------------
# 1. Small enterprise knowledge base
# ---------------------------------------------------------

POLICIES = [
    {
        "source": "HR Leave Policy",
        "text": (
            "Employees must submit planned leave requests at least "
            "three working days in advance. The reporting manager "
            "must approve the request."
        ),
        "keywords": {
            "leave",
            "vacation",
            "holiday",
            "approve",
            "manager",
            "request",
        },
    },
    {
        "source": "Remote Work Policy",
        "text": (
            "Employees may work remotely up to two days per week "
            "after manager approval. Company systems must be accessed "
            "through the corporate VPN."
        ),
        "keywords": {
            "remote",
            "home",
            "work",
            "vpn",
            "manager",
            "approve",
        },
    },
    {
        "source": "Password Policy",
        "text": (
            "Passwords must contain at least twelve characters, "
            "including uppercase, lowercase, a number, and a "
            "special character."
        ),
        "keywords": {
            "password",
            "characters",
            "uppercase",
            "lowercase",
            "number",
            "special",
        },
    },
    {
        "source": "Expense Policy",
        "text": (
            "Employees must submit expense claims within thirty days. "
            "Itemized receipts and project-manager approval are required."
        ),
        "keywords": {
            "expense",
            "claim",
            "receipt",
            "reimbursement",
            "cost",
            "approve",
        },
    },
    {
        "source": "Security Incident Policy",
        "text": (
            "Suspicious emails, lost devices, phishing attempts, and "
            "possible data breaches must be reported immediately to "
            "the Information Security team."
        ),
        "keywords": {
            "security",
            "incident",
            "phishing",
            "email",
            "device",
            "breach",
            "report",
        },
    },
]


# ---------------------------------------------------------
# 2. Basic language normalization
# ---------------------------------------------------------

STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "can",
    "do",
    "does",
    "i",
    "in",
    "is",
    "it",
    "my",
    "of",
    "on",
    "the",
    "to",
    "what",
    "when",
    "where",
    "who",
    "why",
    "with",
}


SYNONYMS = {
    "vacation": "leave",
    "holiday": "leave",
    "approves": "approve",
    "approved": "approve",
    "approval": "approve",
    "remotely": "remote",
    "expenses": "expense",
    "claims": "claim",
    "receipts": "receipt",
    "emails": "email",
    "devices": "device",
    "breaches": "breach",
    "reported": "report",
}


PHRASES = {
    "work from home": "remote work",
}


def normalize_text(text: str) -> set[str]:
    """
    Convert text into clean searchable words.

    Example:
        "Who approves my vacation?"
        becomes:
        {"approve", "leave"}
    """

    text = text.lower()

    for phrase, replacement in PHRASES.items():
        text = text.replace(phrase, replacement)

    words = re.findall(r"[a-z0-9]+", text)

    cleaned_words = set()

    for word in words:
        if word in STOP_WORDS:
            continue

        normalized_word = SYNONYMS.get(word, word)
        cleaned_words.add(normalized_word)

    return cleaned_words


# ---------------------------------------------------------
# 3. Retrieval
# ---------------------------------------------------------

def retrieve_policy(question: str) -> tuple[dict | None, int]:
    """
    Find the policy containing the highest number
    of matching keywords.

    Returns:
        Best policy and number of matched keywords.
    """

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    question_words = normalize_text(question)

    best_policy = None
    best_score = 0

    for policy in POLICIES:
        matched_words = question_words.intersection(
            policy["keywords"]
        )

        score = len(matched_words)

        if score > best_score:
            best_policy = policy
            best_score = score

    return best_policy, best_score


# ---------------------------------------------------------
# 4. Answer generation
# ---------------------------------------------------------

def answer_question(question: str) -> dict:
    """
    Return a grounded answer from the retrieved policy.

    This version does not use an LLM.
    It returns the original policy text.
    """

    policy, score = retrieve_policy(question)

    if policy is None:
        return {
            "supported": False,
            "answer": (
                "I could not find supporting information "
                "in the available company policies."
            ),
            "source": None,
            "score": 0,
        }

    return {
        "supported": True,
        "answer": policy["text"],
        "source": policy["source"],
        "score": score,
    }


# ---------------------------------------------------------
# 5. Terminal application
# ---------------------------------------------------------

def run_application() -> None:
    """Start the terminal-based mini retriever."""

    print("=" * 60)
    print("Enterprise Knowledge Assistant — v0.1")
    print("Type 'exit' to close the application.")
    print("=" * 60)

    while True:
        question = input("\nAsk a question: ").strip()

        if question.lower() == "exit":
            print("Goodbye.")
            break

        if not question:
            print("Please enter a valid question.")
            continue

        result = answer_question(question)

        print("\nAnswer:")
        print(result["answer"])

        if result["supported"]:
            print(f"\nSource: {result['source']}")
            print(
                f"Match score: {result['score']} keyword(s)"
            )
        else:
            print("\nSource: No supporting policy found")


if __name__ == "__main__":
    run_application()