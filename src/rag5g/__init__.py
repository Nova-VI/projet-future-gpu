"""RAG chatbot over 3GPP 5G specifications (TS 23.501 / TS 24.501)."""


def main() -> None:
    from .cli import main as cli_main

    cli_main()
