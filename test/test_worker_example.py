from example.worker.main import CountryWorker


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
