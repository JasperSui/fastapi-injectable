import pytest

from example.worker.main import Capital, CountryWorker
from fastapi_injectable import DependencyCleanupError


def test_worker_releases_dependencies_after_failed_message() -> None:
    failure = RuntimeError("message failed")

    class FailingWorker(CountryWorker):
        def do_something(self, message: str) -> None:
            if message == "first":
                raise failure

    worker = FailingWorker()
    caught: RuntimeError | None = None
    try:
        worker.process(["first"])
    except RuntimeError as exc:
        caught = exc

    assert caught is failure
    first = worker.country.capital
    assert first._is_cleaned_up
    assert first.mayor._is_cleaned_up

    worker.process(["next"])
    assert worker.country.capital is not first
    assert worker.country.capital.mayor is not first.mayor


def test_worker_reports_failed_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    failure = RuntimeError("commit failed")
    cleanup = Capital.cleanup

    def fail_after_cleanup(capital: Capital) -> None:
        cleanup(capital)
        raise failure

    monkeypatch.setattr(Capital, "cleanup", fail_after_cleanup)
    with pytest.raises(DependencyCleanupError) as caught:
        CountryWorker().process(["first"])

    assert caught.value.__cause__ is failure
