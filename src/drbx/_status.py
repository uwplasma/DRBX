"""Console status callbacks for deck-driven runs."""

from collections.abc import Callable
import sys


class ConsoleStatus:
    def __init__(self, prefix: str = ""):
        self.prefix = prefix

    def __call__(self, message: str) -> None:
        print(f"{self.prefix}{message}", flush=True)

    def update(self, message: str, *, final: bool) -> None:
        print(f"\r{self.prefix}{message}", end="\n" if final else "", flush=True)

    def is_terminal(self) -> bool:
        return sys.stdout.isatty()


console_status = ConsoleStatus()


def quiet_status(_message: str) -> None:
    pass


def primary_status(say: Callable[[str], None]) -> Callable[[str], None]:
    if say is quiet_status:
        return say
    import jax

    return quiet_status if jax.process_index() != 0 else say


def report_alert(message: str) -> None:
    print(message, file=sys.stderr, flush=True)
