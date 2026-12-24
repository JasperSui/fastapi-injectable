# ruff: noqa: T201, S101, SLF001

from collections.abc import Generator
from typing import Annotated

from fastapi import Depends

from fastapi_injectable.concurrency import run_coroutine_sync
from fastapi_injectable.util import (
    cleanup_exit_stack_of_func,
    clear_dependency_cache,
    get_injected_obj,
    setup_graceful_shutdown,
)


class Mayor:
    def __init__(self) -> None:
        self._is_cleaned_up = False

    def cleanup(self) -> None:
        print("[Mayor] cleanup called")
        self._is_cleaned_up = True


class Capital:
    def __init__(self, mayor: Mayor) -> None:
        self.mayor = mayor
        self._is_cleaned_up = False

    def cleanup(self) -> None:
        print("[Capital] cleanup called")
        self._is_cleaned_up = True
        self.mayor.cleanup()


class Country:
    def __init__(self, capital: Capital) -> None:
        self.capital = capital

    def do_something(self, message: str) -> None:
        print(f"[Country] do_something for message: {message}")


async def get_mayor() -> Mayor:
    return Mayor()


def get_capital(mayor: Annotated[Mayor, Depends(get_mayor)]) -> Generator[Capital, None, None]:
    capital = Capital(mayor)
    try:
        yield capital
    finally:
        capital.cleanup()


def get_country(capital: Annotated[Capital, Depends(get_capital)]) -> Country:
    return Country(capital)


class CountryWorker:
    def _init_as_consumer(self) -> None:
        self.country: Country = get_injected_obj(get_country)

    def do_something(self, message: str) -> None:
        self.country.do_something(message)

    def process(self, messages: list[str]) -> None:
        """This is a simple worker that processes messages in a loop.

        # NOTE(Jasper Sui):
        # I personally recommend to use initialize the injected object before processing each message,
        # and do the cleanup after processing each message,
        # because it's easier to understand and maintain, and it's quite similar to FastAPI's http request lifecycle.
        """
        for id_, message in enumerate(messages, 1):
            # For each message, reinitialize the injected object as a consumer.
            print(f"[CountryWorker] Processing message {id_} of {len(messages)}")
            try:
                self._init_as_consumer()
                assert self.country is not None
                assert self.country.capital is not None
                assert self.country.capital._is_cleaned_up is False
                assert self.country.capital.mayor is not None
                assert self.country.capital.mayor._is_cleaned_up is False

                # Do something with the injected object.
                print(f"[CountryWorker] Message: {message}")
                self.do_something(message)
            except BaseException as exc:
                # Let generator dependencies see the failure, for example to roll back.
                self._post_message_cleanup(exc)
                raise

            print("[CountryWorker] post message cleanup called")
            self._post_message_cleanup()
            assert self.country is not None
            assert self.country.capital._is_cleaned_up is True
            assert self.country.capital.mayor._is_cleaned_up is True  # type: ignore[unreachable]

            print("-" * 30)

    def _post_message_cleanup(self, exc: BaseException | None = None) -> None:
        try:
            # A failed commit must stop the worker. Keep any original message error.
            run_coroutine_sync(cleanup_exit_stack_of_func(get_country, exc=exc, raise_exception=exc is None))
        finally:
            # The next message must not reuse dependencies from this one.
            run_coroutine_sync(clear_dependency_cache())

        # If you have multiple injected objects, you can use `cleanup_all_exit_stacks` to clean up all of them at once.
        # run_coroutine_sync(cleanup_all_exit_stacks())  # noqa: ERA001


if __name__ == "__main__":
    messages = ["Hello", "World"]

    # Setup graceful shutdown before running the worker to clean up all exit stacks and dependency cache when the program is interrupted.  # noqa: E501
    setup_graceful_shutdown()

    country_worker = CountryWorker()
    country_worker.process(messages)

"""Example output:

[CountryWorker] Processing message 1 of 2
[CountryWorker] Message: Hello
[Country] do_something for message: Hello
[CountryWorker] post message cleanup called
[Capital] cleanup called
[Mayor] cleanup called
------------------------------
[CountryWorker] Processing message 2 of 2
[CountryWorker] Message: World
[Country] do_something for message: World
[CountryWorker] post message cleanup called
[Capital] cleanup called
[Mayor] cleanup called
------------------------------
"""
