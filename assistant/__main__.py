from __future__ import annotations

from .qa import _llm_enabled, answer


def main() -> None:
    mode = "LLM RAG" if _llm_enabled() else "offline extractive"
    print(f"Tarangini HR policy assistant ({mode}). Type 'exit' or 'quit' to stop.")
    while True:
        try:
            question = input("You> ").strip()
        except EOFError:
            print()
            return

        if question.lower() in {"exit", "quit"}:
            return
        if not question:
            continue

        try:
            result = answer(question)
        except RuntimeError as error:
            print(f"Assistant error: {error}")
            if "401" in str(error) or "unauthorized" in str(error).lower():
                print(
                    "Authentication failed. Check LLM_API_KEY and the provider's "
                    "LLM_BASE_URL. Do not share your key."
                )
            continue

        print(f"Assistant: {result['answer']}")
        if result["section"] is None:
            print("Section: Not found; please ask HR.")
        else:
            print(f"Section: {result['section']}")


if __name__ == "__main__":
    main()
