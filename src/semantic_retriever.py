from functools import lru_cache
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# This is only a starting threshold.
# We will calibrate it later using evaluation data.
MINIMUM_SIMILARITY = 0.30


# ---------------------------------------------------------
# 2. Enterprise knowledge base
# ---------------------------------------------------------
POLICIES = [
    {
        "source": "HR Leave Policy",
        "text": (
            "Employees must submit planned leave requests at least "
            "three working days in advance. The reporting manager "
            "must approve the request before leave begins."
        ),
    },
    {
        "source": "Remote Work Policy",
        "text": (
            "Employees may work remotely up to two days per week "
            "after receiving approval from their reporting manager. "
            "Company systems must be accessed through the corporate VPN."
        ),
    },
    {
        "source": "Password Policy",
        "text": (
            "Passwords must contain at least twelve characters, "
            "including an uppercase letter, a lowercase letter, "
            "a number, and a special character."
        ),
    },
    {
        "source": "Expense Policy",
        "text": (
            "Employees must submit business expense claims within "
            "thirty days of purchase. An itemized receipt and approval "
            "from the project manager are required."
        ),
    },
    {
        "source": "Security Incident Policy",
        "text": (
            "Suspicious emails, lost devices, phishing attempts, and "
            "possible data breaches must be reported immediately to "
            "the Information Security team."
        ),
    },
]

# ---------------------------------------------------------
# 3. Load the embedding model
# ---------------------------------------------------------

@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """
    Load and remember the embedding model.

    The first call downloads or loads the model.
    Later calls reuse the same model.
    """

    return SentenceTransformer(
        MODEL_NAME,
        device="cpu",
    )

# ---------------------------------------------------------
# 4. Create policy embeddings once
# ---------------------------------------------------------
@lru_cache(maxsize=1)
def get_policy_embeddings():
    """
    Convert all policy texts into embeddings.

    These embeddings are created once and then reused
    for every user question.
    """

    policy_texts = [ policy["text"] for policy in POLICIES]

    return get_model().encode(policy_texts)





# ---------------------------------------------------------
# 5. Rank policies by semantic similarity
# ---------------------------------------------------------

def rank_policies(question: str,) -> list[tuple[dict[str, str], float]]:
    """
    Compare the question with every policy.

    Returns policies ordered from the highest similarity score to the lowest similarity score.
    """

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    model = get_model()

    question_embedding = model.encode([question])
    policy_embeddings = get_policy_embeddings()

    similarity_scores = model.similarity(
        question_embedding,
        policy_embeddings,
    )[0]

    ranked_results = []

    for index, policy in enumerate(POLICIES):
        score = float(similarity_scores[index].item())

        ranked_results.append(
            (policy, score)
        )

    ranked_results.sort(
        key=lambda result: result[1],
        reverse=True,
    )

    return ranked_results

# ---------------------------------------------------------
# 6. Retrieve the best policy
# ---------------------------------------------------------

def retrieve_policy( question: str, minimum_similarity: float = MINIMUM_SIMILARITY, ) -> tuple[dict[str, str] | None, float]:
    """
    Return the most similar policy when its score
    passes the minimum threshold.
    """

    ranked_results = rank_policies(question)

    best_policy, best_score = ranked_results[0]

    if best_score < minimum_similarity:
        return None, best_score

    return best_policy, best_score

# ---------------------------------------------------------
# 7. Return a grounded answer
# ---------------------------------------------------------

def answer_question(question: str) -> dict:
    """
    Return the retrieved policy text as the answer.

    This remains an extractive answer.
    Module 3 will add local LLM generation.
    """

    policy, score = retrieve_policy(question)

    if policy is None:
        return {
            "supported": False,
            "answer": (
                "I could not find enough supporting information "
                "in the available company policies."
            ),
            "source": None,
            "score": score,
        }

    return {
        "supported": True,
        "answer": policy["text"],
        "source": policy["source"],
        "score": score,
    }



# ---------------------------------------------------------
# 8. Terminal application
# ---------------------------------------------------------

def run_application() -> None:
    """Run the semantic policy assistant."""

    print("Loading the local embedding model...")

    # Load everything before accepting a question.
    get_model()
    get_policy_embeddings()

    print("=" * 64)
    print("Enterprise Knowledge Assistant — v0.2")
    print("Semantic Embedding Retriever")
    print("Type 'exit' to close the application.")
    print("=" * 64)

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
        else:
            print("\nSource: No supporting policy found")

        print(
            "Semantic similarity: "
            f"{result['score']:.3f}"
        )


if __name__ == "__main__":
    run_application()