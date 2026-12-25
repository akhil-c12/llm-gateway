from llm_gateway.circuit import CircuitBreaker, State


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def make(threshold: int = 3, reset: float = 10.0) -> tuple[CircuitBreaker, FakeClock]:
    clock = FakeClock()
    return CircuitBreaker(threshold, reset, clock=clock), clock


def test_opens_after_threshold_consecutive_failures() -> None:
    cb, _ = make(threshold=3)
    for _ in range(2):
        cb.record_failure()
        assert cb.state is State.CLOSED
    cb.record_failure()
    assert cb.state is State.OPEN
    assert not cb.allow()


def test_success_resets_failure_count() -> None:
    cb, _ = make(threshold=3)
    cb.record_failure()
    cb.record_failure()
    cb.record_success()
    cb.record_failure()
    cb.record_failure()
    assert cb.state is State.CLOSED


def test_half_open_after_timeout_allows_single_probe() -> None:
    cb, clock = make(threshold=1, reset=10)
    cb.record_failure()
    clock.now = 9.9
    assert not cb.allow()
    clock.now = 10.0
    assert cb.state is State.HALF_OPEN
    assert cb.allow()  # the probe
    assert not cb.allow()  # concurrent callers wait for the probe's result


def test_successful_probe_closes() -> None:
    cb, clock = make(threshold=1, reset=10)
    cb.record_failure()
    clock.now = 10
    assert cb.allow()
    cb.record_success()
    assert cb.state is State.CLOSED
    assert cb.allow()


def test_failed_probe_reopens_for_a_full_timeout() -> None:
    cb, clock = make(threshold=5, reset=10)
    for _ in range(5):
        cb.record_failure()
    clock.now = 10
    assert cb.allow()
    cb.record_failure()  # one failure in half-open is enough to trip again
    assert cb.state is State.OPEN
    clock.now = 19.9
    assert not cb.allow()
    clock.now = 20
    assert cb.allow()
