"""Shared HTTP client with retry/backoff, rate limiting, and error wrapping."""

import datetime as dt
import math
import random
import threading
import time
from collections.abc import Callable, Collection, Mapping
from email.utils import parsedate_to_datetime
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Self

import httpx

from korpus.exceptions import RateLimitError, SourceFetchError, SourceNotFoundError


def _default_user_agent() -> str:
    try:
        pkg_version = version("korpus")
    except PackageNotFoundError:  # pragma: no cover - fallback when not installed
        pkg_version = "0.1.0"
    return f"korpus/{pkg_version}"


def _parse_retry_after(
    value: str | None,
    *,
    now: dt.datetime | None = None,
) -> float | None:
    """Parse an HTTP ``Retry-After`` header value into non-negative seconds."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        seconds = float(stripped)
    except ValueError:
        try:
            target_dt = parsedate_to_datetime(stripped)
        except (TypeError, ValueError):
            return None
        if target_dt.tzinfo is None:
            target_dt = target_dt.replace(tzinfo=dt.UTC)
        reference = now if now is not None else dt.datetime.now(dt.UTC)
        return max(0.0, (target_dt - reference).total_seconds())
    if not math.isfinite(seconds):
        return None
    return max(0.0, seconds)


class RateLimiter:
    """Thread-safe minimum-interval rate limiter for outbound requests.

    Callers specify at most one of ``requests_per_second`` or ``min_interval``.
    When neither is supplied, :meth:`acquire` is a no-op returning ``0.0``.
    """

    def __init__(
        self,
        requests_per_second: float | None = None,
        *,
        min_interval: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if requests_per_second is not None and min_interval is not None:
            raise ValueError("Provide either 'requests_per_second' or 'min_interval', not both.")

        if requests_per_second is not None:
            if not math.isfinite(requests_per_second) or requests_per_second <= 0:
                raise ValueError(
                    f"requests_per_second must be a positive finite number, "
                    f"got {requests_per_second!r}."
                )
            interval = 1.0 / requests_per_second
        elif min_interval is not None:
            if not math.isfinite(min_interval) or min_interval < 0:
                raise ValueError(
                    f"min_interval must be a non-negative finite number, got {min_interval!r}."
                )
            interval = float(min_interval)
        else:
            interval = 0.0

        self._min_interval = interval
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next_allowed_time: float | None = None

    @property
    def min_interval(self) -> float:
        """Minimum interval in seconds enforced between consecutive requests."""
        return self._min_interval

    def acquire(self) -> float:
        """Wait if necessary to satisfy the rate limit, returning slept seconds."""
        if self._min_interval <= 0.0:
            return 0.0

        with self._lock:
            now = self._clock()
            if self._next_allowed_time is None or now >= self._next_allowed_time:
                wait_time = 0.0
                self._next_allowed_time = now + self._min_interval
            else:
                wait_time = self._next_allowed_time - now
                self._next_allowed_time += self._min_interval

        if wait_time > 0.0:
            self._sleep(wait_time)
        return wait_time


class HttpClient:
    """Lightweight synchronous HTTP client with retries, backoff, and rate limiting.

    Wraps :class:`httpx.Client` to provide consistent timeouts, User-Agent/header
    configuration, exponential backoff retries on transient transport errors and
    HTTP 429/5xx responses, optional rate limiting, and translation of HTTP errors
    into :mod:`korpus.exceptions`.
    """

    def __init__(
        self,
        *,
        base_url: str = "",
        timeout: float | httpx.Timeout = 30.0,
        headers: Mapping[str, str] | None = None,
        user_agent: str | None = None,
        follow_redirects: bool = True,
        max_retries: int = 3,
        backoff_factor: float = 0.5,
        max_backoff: float = 60.0,
        jitter: float = 0.0,
        retry_statuses: Collection[int] | None = None,
        rate_limiter: RateLimiter | None = None,
        requests_per_second: float | None = None,
        min_request_interval: float | None = None,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_retries < 0:
            raise ValueError(f"max_retries must be non-negative, got {max_retries}.")
        if not math.isfinite(backoff_factor) or backoff_factor < 0:
            raise ValueError(f"backoff_factor must be non-negative, got {backoff_factor!r}.")
        if not math.isfinite(max_backoff) or max_backoff < 0:
            raise ValueError(f"max_backoff must be non-negative, got {max_backoff!r}.")
        if not math.isfinite(jitter) or not 0.0 <= jitter <= 1.0:
            raise ValueError(f"jitter must be between 0.0 and 1.0, got {jitter!r}.")
        if isinstance(timeout, int | float) and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError(f"timeout must be a positive finite number, got {timeout!r}.")

        if rate_limiter is not None and (
            requests_per_second is not None or min_request_interval is not None
        ):
            raise ValueError(
                "Provide either 'rate_limiter' or rate parameters "
                "('requests_per_second' / 'min_request_interval'), not both."
            )

        if rate_limiter is not None:
            self._rate_limiter: RateLimiter | None = rate_limiter
        elif requests_per_second is not None or min_request_interval is not None:
            self._rate_limiter = RateLimiter(
                requests_per_second=requests_per_second,
                min_interval=min_request_interval,
                sleep=sleep,
            )
        else:
            self._rate_limiter = None

        self.max_retries = max_retries
        self.backoff_factor = float(backoff_factor)
        self.max_backoff = float(max_backoff)
        self.jitter = float(jitter)
        self._retry_statuses = frozenset(retry_statuses) if retry_statuses is not None else None
        self._sleep = sleep

        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            merged_headers = dict(headers) if headers is not None else {}
            if user_agent is not None:
                merged_headers["User-Agent"] = user_agent
            elif not any(key.lower() == "user-agent" for key in merged_headers):
                merged_headers["User-Agent"] = _default_user_agent()

            self._client = httpx.Client(
                base_url=base_url,
                timeout=timeout,
                headers=merged_headers,
                follow_redirects=follow_redirects,
                transport=transport,
            )
            self._owns_client = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying :class:`httpx.Client` if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def _should_retry_status(self, status_code: int) -> bool:
        if self._retry_statuses is not None:
            return status_code in self._retry_statuses
        return status_code == 429 or 500 <= status_code < 600

    def _compute_backoff(self, attempt: int, retry_after: float | None = None) -> float:
        if retry_after is not None:
            return min(retry_after, self.max_backoff)
        if self.backoff_factor == 0.0 or self.max_backoff == 0.0:
            delay = 0.0
        else:
            try:
                delay = min(self.backoff_factor * (2.0**attempt), self.max_backoff)
            except OverflowError:
                delay = self.max_backoff
        if self.jitter > 0.0 and delay > 0.0:
            factor = 1.0 + random.uniform(-self.jitter, self.jitter)
            delay = min(self.max_backoff, max(0.0, delay * factor))
        return float(delay)

    def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        """Send an HTTP request with rate limiting, retries, and domain error wrapping."""
        total_attempts = 1 + self.max_retries

        for attempt in range(total_attempts):
            if self._rate_limiter is not None:
                self._rate_limiter.acquire()

            try:
                response = self._client.request(method, url, **kwargs)
            except httpx.TimeoutException as exc:
                if attempt < self.max_retries:
                    self._sleep(self._compute_backoff(attempt))
                    continue
                raise SourceFetchError(
                    f"Request timed out after {attempt + 1} attempt(s) for {url}: {exc}",
                    url=url,
                    attempts=attempt + 1,
                ) from exc
            except httpx.TransportError as exc:
                if attempt < self.max_retries:
                    self._sleep(self._compute_backoff(attempt))
                    continue
                raise SourceFetchError(
                    f"Transport error after {attempt + 1} attempt(s) for {url}: {exc}",
                    url=url,
                    attempts=attempt + 1,
                ) from exc
            except httpx.HTTPError as exc:
                raise SourceFetchError(
                    f"HTTP error for {url}: {exc}",
                    url=url,
                    attempts=attempt + 1,
                ) from exc

            request_url = str(response.url) if response.url else url
            status = response.status_code

            if status == 404:
                response.close()
                raise SourceNotFoundError(
                    f"Resource not found (HTTP 404) at {request_url}.",
                    url=request_url,
                    status_code=404,
                )

            if self._should_retry_status(status):
                retry_after = (
                    _parse_retry_after(response.headers.get("Retry-After"))
                    if status in (429, 503)
                    else None
                )
                response.close()
                if attempt < self.max_retries:
                    self._sleep(self._compute_backoff(attempt, retry_after=retry_after))
                    continue
                if status == 429:
                    raise RateLimitError(
                        f"Rate limited (HTTP 429) by {request_url} after {attempt + 1} attempt(s).",
                        url=request_url,
                        status_code=429,
                        attempts=attempt + 1,
                        retry_after=retry_after,
                    )
                raise SourceFetchError(
                    f"Upstream server returned HTTP {status} for {request_url} "
                    f"after {attempt + 1} attempt(s).",
                    url=request_url,
                    status_code=status,
                    attempts=attempt + 1,
                )

            if status >= 400:
                response.close()
                raise SourceFetchError(
                    f"Upstream request failed with HTTP {status} for {request_url}.",
                    url=request_url,
                    status_code=status,
                    attempts=attempt + 1,
                )

            return response

        raise AssertionError("Unreachable retry loop termination.")  # pragma: no cover

    def get(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        """Perform an HTTP GET request."""
        return self.request("GET", url, params=params, headers=headers, **kwargs)

    def post(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        json: Any = None,
        data: Any = None,
        **kwargs: Any,
    ) -> httpx.Response:
        """Perform an HTTP POST request."""
        return self.request(
            "POST",
            url,
            params=params,
            headers=headers,
            json=json,
            data=data,
            **kwargs,
        )

    def get_json(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Perform an HTTP GET request and decode the JSON response body."""
        response = self.get(url, params=params, headers=headers, **kwargs)
        request_url = str(response.url) if response.url else url
        try:
            return response.json()
        except ValueError as exc:
            raise SourceFetchError(
                f"Failed to decode JSON response from {request_url}: {exc}",
                url=request_url,
                status_code=response.status_code,
            ) from exc

    def get_text(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> str:
        """Perform an HTTP GET request and return the decoded text body."""
        return self.get(url, params=params, headers=headers, **kwargs).text

    def get_bytes(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> bytes:
        """Perform an HTTP GET request and return the raw response bytes."""
        return self.get(url, params=params, headers=headers, **kwargs).content


__all__ = [
    "HttpClient",
    "RateLimiter",
]
