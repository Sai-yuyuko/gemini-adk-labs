"""Reusable exponential backoff utilities for Gemini API rate-limit errors."""

from __future__ import annotations

import functools
import logging
import random
import time
from typing import Callable, ParamSpec, TypeVar

from google.genai.errors import ClientError

logger = logging.getLogger(__name__)

P = ParamSpec("P")
T = TypeVar("T")


def is_rate_limit_error(exc: BaseException) -> bool:
    """Return True if the exception represents an HTTP 429 RESOURCE_EXHAUSTED error."""
    if not isinstance(exc, ClientError):
        return False

    code = getattr(exc, "code", None)
    status = getattr(exc, "status", None)
    return (
        code == 429
        or status == "RESOURCE_EXHAUSTED"
        or "429" in str(exc)
        or "RESOURCE_EXHAUSTED" in str(exc)
    )


def call_with_retry(
    func: Callable[P, T],
    *args: P.args,
    max_retries: int = 5,
    initial_delay: float = 1.0,
    backoff_factor: float = 2.0,
    max_delay: float = 60.0,
    jitter: bool = True,
    **kwargs: P.kwargs,
) -> T:
    """Execute a callable with exponential backoff on HTTP 429 ClientError.

    Args:
        func: Callable that invokes the Gemini API.
        *args: Positional arguments forwarded to ``func``.
        max_retries: Maximum number of retry attempts after the initial call.
        initial_delay: Base delay in seconds before the first retry.
        backoff_factor: Multiplier applied to the delay after each failed attempt.
        max_delay: Upper bound in seconds for any single sleep interval.
        jitter: Whether to add uniform random jitter to avoid thundering herds.
        **kwargs: Keyword arguments forwarded to ``func``.

    Returns:
        The return value of ``func(*args, **kwargs)``.

    Raises:
        google.genai.errors.ClientError: Re-raised immediately for non-429 errors,
            or after all retry attempts are exhausted.
    """
    delay = initial_delay

    for attempt in range(max_retries + 1):
        try:
            return func(*args, **kwargs)
        except ClientError as exc:
            if not is_rate_limit_error(exc) or attempt >= max_retries:
                raise

            sleep_seconds = min(delay, max_delay)
            if jitter:
                sleep_seconds *= random.uniform(0.8, 1.2)

            logger.warning(
                "Rate limited (HTTP 429 RESOURCE_EXHAUSTED) on attempt %d/%d. "
                "Retrying in %.2fs...",
                attempt + 1,
                max_retries,
                sleep_seconds,
            )
            time.sleep(sleep_seconds)
            delay = min(delay * backoff_factor, max_delay)

    # Unreachable, kept for type checkers.
    raise RuntimeError("Retry loop exited unexpectedly.")


def retry_on_rate_limit(
    max_retries: int = 5,
    initial_delay: float = 1.0,
    backoff_factor: float = 2.0,
    max_delay: float = 60.0,
    jitter: bool = True,
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Decorator wrapping a function with HTTP 429 exponential backoff retry logic."""

    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            return call_with_retry(
                func,
                *args,
                max_retries=max_retries,
                initial_delay=initial_delay,
                backoff_factor=backoff_factor,
                max_delay=max_delay,
                jitter=jitter,
                **kwargs,
            )

        return wrapper

    return decorator
