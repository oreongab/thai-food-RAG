"""OpenRouter embeddings with a fixed free model and safe local logging."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx
import numpy as np

OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"
OPENROUTER_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"
OPENROUTER_EMBEDDING_DIMENSION = 2048
OPENROUTER_MAX_INPUT_TOKENS = 32768
OPENROUTER_MAX_BATCH_ITEMS = 64
_MODEL_SLUG = "nvidia/nemotron-3.5-embed-1b"


class EmbeddingRequestError(RuntimeError):
    """Sanitized API error that never includes request text or credentials."""


@dataclass
class OpenRouterEmbeddingClient:
    """Small client for one fixed, zero-price OpenRouter embedding model."""

    api_key: str = field(repr=False)
    timeout_seconds: float = 120.0
    min_request_interval_seconds: float = 60.0
    max_retries: int = 4
    retry_backoff_seconds: float = 60.0
    max_retry_backoff_seconds: float = 900.0
    _last_request_started_at: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.api_key = self.api_key.strip()
        if not self.api_key or self.api_key == "sk-or-v1-...":
            raise ValueError("ตั้ง OPENROUTER_API_KEY ใน .env ก่อนเรียก embeddings")
        if self.min_request_interval_seconds < 0:
            raise ValueError("min_request_interval_seconds ต้องไม่ติดลบ")
        if self.max_retries < 0:
            raise ValueError("max_retries ต้องไม่ติดลบ")
        if self.retry_backoff_seconds <= 0 or self.max_retry_backoff_seconds <= 0:
            raise ValueError("retry backoff ต้องมากกว่า 0")
        self._client = httpx.Client(
            timeout=httpx.Timeout(self.timeout_seconds, connect=15.0),
            follow_redirects=False,
        )

    def _wait_for_request_slot(self) -> None:
        if self._last_request_started_at is not None and self.min_request_interval_seconds > 0:
            wait_seconds = self.min_request_interval_seconds - (
                time.monotonic() - self._last_request_started_at
            )
            if wait_seconds > 0:
                time.sleep(wait_seconds)
        self._last_request_started_at = time.monotonic()

    def _retry_delay_seconds(self, retry_number: int, retry_after: str | None) -> float:
        """Use Retry-After when valid; otherwise apply capped exponential backoff."""
        delay = min(
            self.retry_backoff_seconds * (2 ** (retry_number - 1)),
            self.max_retry_backoff_seconds,
        )
        if retry_after:
            try:
                server_delay = float(retry_after)
            except ValueError:
                try:
                    retry_at = parsedate_to_datetime(retry_after)
                    if retry_at.tzinfo is None:
                        retry_at = retry_at.replace(tzinfo=timezone.utc)
                    server_delay = max(
                        (retry_at - datetime.now(timezone.utc)).total_seconds(), 0.0
                    )
                except (TypeError, ValueError, OverflowError):
                    server_delay = delay
            if server_delay >= 0:
                delay = min(server_delay, self.max_retry_backoff_seconds)
        return delay

    def _report_retry(
        self, reason: str, retry_number: int, delay_seconds: float, request_id: str | None
    ) -> None:
        request_suffix = f" request_id={request_id}" if request_id else ""
        print(
            f"OpenRouter embeddings {reason}; retry {retry_number}/{self.max_retries} "
            f"in {delay_seconds:.0f}s.{request_suffix}"
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OpenRouterEmbeddingClient":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def embed_batch(self, texts: list[str], *, input_type: str) -> np.ndarray:
        """Embed a small batch; callers own batching, progress, and local checkpoints."""
        if input_type not in {"query", "passage"}:
            raise ValueError("input_type ต้องเป็น query หรือ passage")
        if not texts or len(texts) > OPENROUTER_MAX_BATCH_ITEMS:
            raise ValueError(f"ส่งได้ 1–{OPENROUTER_MAX_BATCH_ITEMS} ข้อความต่อ request")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("ทุก input ต้องเป็นข้อความที่ไม่ว่าง")

        retryable_statuses = {408, 429, 500, 502, 503, 504}
        response = None
        for attempt in range(self.max_retries + 1):
            self._wait_for_request_slot()
            try:
                response = self._client.post(
                    OPENROUTER_EMBEDDINGS_URL,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": OPENROUTER_EMBEDDING_MODEL,
                        "input": texts,
                        "input_type": input_type,
                        "encoding_format": "float",
                    },
                )
            except httpx.HTTPError as error:
                if attempt < self.max_retries:
                    retry_number = attempt + 1
                    delay = self._retry_delay_seconds(retry_number, None)
                    reason = (
                        "timeout/network error"
                        if isinstance(error, httpx.TimeoutException)
                        else "network error"
                    )
                    self._report_retry(reason, retry_number, delay, None)
                    time.sleep(delay)
                    continue
                reason = "timeout" if isinstance(error, httpx.TimeoutException) else "network error"
                raise EmbeddingRequestError(
                    f"OpenRouter embeddings {reason} หลัง retry {self.max_retries} ครั้ง; "
                    "batch นี้ยังไม่ถูกบันทึกและสามารถ resume ได้"
                ) from None

            if response.is_success:
                break

            request_id = response.headers.get("x-request-id")
            if response.status_code in retryable_statuses and attempt < self.max_retries:
                retry_number = attempt + 1
                delay = self._retry_delay_seconds(
                    retry_number, response.headers.get("retry-after")
                )
                self._report_retry(
                    f"HTTP {response.status_code}", retry_number, delay, request_id
                )
                time.sleep(delay)
                continue

            request_suffix = f" request_id={request_id}" if request_id else ""
            if response.status_code == 429:
                raise EmbeddingRequestError(
                    f"OpenRouter rate limit/โควตา free ยังไม่พร้อมหลัง retry "
                    f"{self.max_retries} ครั้ง; batch นี้ยังไม่ถูกบันทึกและสามารถ resume ได้"
                    + request_suffix
                )
            if response.status_code in retryable_statuses:
                raise EmbeddingRequestError(
                    f"OpenRouter embeddings HTTP {response.status_code} หลัง retry "
                    f"{self.max_retries} ครั้ง; batch นี้ยังไม่ถูกบันทึกและสามารถ resume ได้"
                    + request_suffix
                )
            raise EmbeddingRequestError(
                f"OpenRouter embeddings ตอบ HTTP {response.status_code}; "
                "ไม่แสดง response body, input หรือ API key" + request_suffix
            ) from None

        if response is None or not response.is_success:
            raise EmbeddingRequestError("OpenRouter embeddings ไม่ได้คืน response สำเร็จ")
        request_id = response.headers.get("x-request-id")
        request_suffix = f" request_id={request_id}" if request_id else ""

        try:
            payload = response.json()
            response_model = str(payload.get("model", "")).lower()
            rows = payload.get("data")
            if response_model and _MODEL_SLUG not in response_model:
                raise ValueError("unexpected model")
            if not isinstance(rows, list) or len(rows) != len(texts):
                raise ValueError("wrong response item count")
            indexed = sorted(rows, key=lambda row: int(row["index"]))
            if [int(row["index"]) for row in indexed] != list(range(len(texts))):
                raise ValueError("invalid response ordering")
            vectors = np.asarray([row["embedding"] for row in indexed], dtype=np.float32)
        except (KeyError, TypeError, ValueError, OverflowError):
            raise EmbeddingRequestError(
                "OpenRouter embeddings response ไม่ตรง schema หรือคืน model อื่น"
                + request_suffix
            ) from None

        expected_shape = (len(texts), OPENROUTER_EMBEDDING_DIMENSION)
        if vectors.shape != expected_shape or not np.isfinite(vectors).all():
            raise EmbeddingRequestError(
                f"embedding มี shape/ค่าผิดคาด (ต้องเป็น {expected_shape})" + request_suffix
            )
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms <= 0):
            raise EmbeddingRequestError("embedding มีเวกเตอร์ศูนย์" + request_suffix)
        return vectors / norms
