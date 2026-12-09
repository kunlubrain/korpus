"""Exception hierarchy for the korpus library."""


class KorpusError(Exception):
    """Base exception for all domain-specific errors raised by korpus."""


class SourceNotFoundError(KorpusError):
    """Raised when a requested document or resource cannot be found in a source."""

    def __init__(
        self,
        message: str,
        *,
        url: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.url = url
        self.status_code = status_code


class SourceFetchError(KorpusError):
    """Raised when fetching data from an upstream data source fails."""

    def __init__(
        self,
        message: str,
        *,
        url: str | None = None,
        status_code: int | None = None,
        attempts: int | None = None,
    ) -> None:
        super().__init__(message)
        self.url = url
        self.status_code = status_code
        self.attempts = attempts


class RateLimitError(SourceFetchError):
    """Raised when an upstream source rate-limits requests and retries are exhausted."""

    def __init__(
        self,
        message: str,
        *,
        url: str | None = None,
        status_code: int | None = 429,
        attempts: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(
            message,
            url=url,
            status_code=status_code,
            attempts=attempts,
        )
        self.retry_after = retry_after


__all__ = [
    "KorpusError",
    "RateLimitError",
    "SourceFetchError",
    "SourceNotFoundError",
]
