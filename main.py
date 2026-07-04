import argparse

from orchestrator import Orchestrator, run_tests


def interactive_shell(orchestrator: Orchestrator):
    print("\n💬 Entering interactive mode (type 'exit' to quit)")
    print("─" * 60)

    while True:
        try:
            query = input("\n📝 Your question: ").strip()
            if query.lower() in {"exit", "quit", "q"}:
                print("\n👋 Exiting. Goodbye!")
                break
            if query:
                orchestrator.run(query)
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Goodbye!")
            break


def main():
    parser = argparse.ArgumentParser(description="Run the LangGraph multi-agent study assistant.")
    parser.add_argument("--query", help="Run a single query and print the answer.")
    parser.add_argument(
        "--run-tests",
        action="store_true",
        help="Run the built-in LangGraph smoke queries before exiting.",
    )
    args = parser.parse_args()

    orchestrator = Orchestrator()

    if args.run_tests:
        run_tests(orchestrator)
        return

    if args.query:
        result = orchestrator.run(args.query)
        print(result["answer"])
        return

    interactive_shell(orchestrator)


if __name__ == "__main__":
    main()
