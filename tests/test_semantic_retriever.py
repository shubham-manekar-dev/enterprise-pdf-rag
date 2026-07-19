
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