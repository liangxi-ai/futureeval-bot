"""Small JSON-over-HTTP helper shared by the Metaculus, LLM and search clients."""

from __future__ import annotations

import http.client
import json
import random
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import urlsplit

USER_AGENT = "futureeval-bot/1.0"
MAX_RETRY_DELAY = 60.0

# (method, url, headers, body, timeout) -> (status, response headers, response body)
Transport = Callable[
    [str, str, Mapping[str, str], bytes | None, float],
    tuple[int, Mapping[str, str], bytes],
]


class HttpError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class _SameHostRedirects(urllib.request.HTTPRedirectHandler):
    """urllib forwards credential headers on redirects, so never leave the origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old, new = urlsplit(req.full_url), urlsplit(newurl)
        if (old.scheme, old.netloc) != (new.scheme, new.netloc):
            fp.close()
            raise HttpError(f"refused cross-origin redirect to {new.netloc}", code)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_SameHostRedirects)


def urllib_transport(method, url, headers, body, timeout):
    request = urllib.request.Request(url, data=body, headers=dict(headers), method=method)
    try:
        with _opener.open(request, timeout=timeout) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as exc:
        with exc:
            return exc.code, dict(exc.headers), exc.read()


def _retry_delay(attempt: int, backoff: float, headers: Mapping[str, str]) -> float:
    retry_after = {k.lower(): v for k, v in headers.items()}.get("retry-after", "")
    if retry_after.isdigit():
        return min(float(retry_after), MAX_RETRY_DELAY)
    return min(backoff * 2**attempt + random.uniform(0, backoff / 4), MAX_RETRY_DELAY)


def request_json(
    method: str,
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    payload: Any = None,
    timeout: float = 30.0,
    retries: int = 3,
    backoff: float = 1.0,
    retry_network_errors: bool = True,
    transport: Transport | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """Send a request, retrying HTTP 429/5xx (and network errors) with backoff."""
    transport = transport or urllib_transport
    all_headers = {"Accept": "application/json", "User-Agent": USER_AGENT, **(headers or {})}
    body = None
    if payload is not None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        all_headers["Content-Type"] = "application/json"
    parts = urlsplit(url)
    label = f"{method} {parts.netloc}{parts.path}"

    for attempt in range(retries + 1):
        response_headers: Mapping[str, str] = {}
        try:
            status, response_headers, raw = transport(method, url, all_headers, body, timeout)
        except (OSError, http.client.HTTPException) as exc:
            error = HttpError(f"{label} failed: {type(exc).__name__}: {exc}")
            retryable = retry_network_errors
        else:
            text = raw.decode("utf-8", "replace")
            if 200 <= status < 300:
                if not text.strip():
                    return {}
                try:
                    return json.loads(text)
                except ValueError:
                    raise HttpError(f"{label} returned invalid JSON", status) from None
            error = HttpError(f"{label} returned HTTP {status}: {text[:300]}", status)
            retryable = status == 429 or status >= 500
        if not retryable or attempt == retries:
            raise error
        sleep(_retry_delay(attempt, backoff, response_headers))
    raise AssertionError("unreachable")
