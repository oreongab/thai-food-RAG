"""Typhoon Chat Completions client."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Protocol
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger("uvicorn.error")


class ChatError(RuntimeError):
    """Error raised when LLM routing, generation, or validation fails."""


class MissingRecipeCitation(ChatError):
    """Error raised when a recipe answer lacks verifiable source citations."""


class ChatProvider(Protocol):
    def generate(self, messages: list[dict]) -> dict: ...


@dataclass
class TyphoonChat:
    api_key: str = field(repr=False)
    model: str = "typhoon-v2.5-30b-a3b-instruct"
    base_url: str = "https://api.opentyphoon.ai/v1"

    @classmethod
    def from_env(cls) -> TyphoonChat:
        key = os.getenv("OPENTYPHOON_API_KEY", "").strip()
        if not key:
            raise ChatError("ยังไม่ได้ตั้งค่า OPENTYPHOON_API_KEY ที่เซิร์ฟเวอร์")
        base = os.getenv("OPENTYPHOON_BASE_URL", cls.base_url).strip().rstrip("/")
        parsed = urlsplit(base)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.query
            or parsed.fragment
        ):
            raise ChatError("ตั้งค่า OPENTYPHOON_BASE_URL เป็น HTTPS endpoint ของผู้ให้บริการ")
        return cls(key, os.getenv("OPENTYPHOON_MODEL", cls.model).strip() or cls.model, base)

    def generate(self, messages: list[dict]) -> dict:
        started = time.perf_counter()
        try:
            with httpx.Client(timeout=httpx.Timeout(90, connect=10)) as client:
                response = client.post(
                    self.base_url + "/chat/completions",
                    headers={"Authorization": "Bearer " + self.api_key},
                    json={
                        "model": self.model,
                        "messages": messages,
                        "temperature": 0.2,
                        "max_tokens": 2000,
                        "stream": False,
                    },
                )
                response.raise_for_status()
                payload = response.json()
            choice = payload["choices"][0]
            answer = choice["message"]["content"].strip()
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if status == 429:
                raise ChatError("Typhoon รับคำขอถึงขีดจำกัดแล้ว กรุณาลองใหม่อีกครั้ง") from None
            raise ChatError(f"Typhoon ตอบกลับ HTTP {status}") from None
        except (httpx.RequestError, ValueError, KeyError, IndexError, AttributeError, TypeError):
            raise ChatError("เชื่อมต่อ Typhoon หรืออ่านคำตอบไม่สำเร็จ กรุณาลองใหม่อีกครั้ง") from None
        finally:
            logger.info(
                "chat_timing stage=typhoon duration_ms=%.0f",
                (time.perf_counter() - started) * 1000,
            )
        if not answer or choice.get("finish_reason") != "stop":
            raise ChatError("Typhoon ส่งคำตอบมาไม่ครบ กรุณาลองถามให้เจาะจงขึ้น")
        return {
            "text": answer,
            "model": payload.get("model", self.model),
            "usage": payload.get("usage"),
        }
