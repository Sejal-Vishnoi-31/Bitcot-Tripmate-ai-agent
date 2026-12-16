"""Terminal interface for TripMate AI Travel Assistant."""

from tripmate.agent import run_agent
from tripmate.config import load_settings
from tripmate.utils.exceptions import TripMateError
from tripmate.utils.logger import setup_logger


def main() -> None:
    """Run an interactive terminal chat loop for TripMate."""
    settings = load_settings()
    logger = setup_logger(
        log_file=settings.log_file,
        level=settings.log_level,
        logger_name="tripmate.cli",
    )

    print("=" * 60)
    print("Welcome to TripMate - Your AI Travel Assistant!")
    print("Supported destinations: Tokyo, Bangkok, Barcelona, Reykjavik")
    print("Ask about visas, customs, packing, safety, or seasonal weather.")
    print("Type 'exit' or 'quit' to end the session.")
    print("=" * 60)

    while True:
        try:
            user_input = input("\nYou: ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye! Safe travels.")
            break

        if user_input.strip().lower() in {"exit", "quit"}:
            print("Goodbye! Safe travels.")
            break

        try:
            answer = run_agent(user_input, logger=logger)
            print(f"\nTripMate: {answer}")
        except TripMateError as exc:
            print(f"\nTripMate Error: {exc}")
        except Exception as exc:
            print(f"\nUnexpected error: {exc}")


if __name__ == "__main__":
    main()
