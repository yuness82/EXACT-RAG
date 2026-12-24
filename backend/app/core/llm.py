import json
import re
import time
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

T = TypeVar("T", bound=BaseModel)
logger = get_logger(__name__)


class LLMResponse(BaseModel):
    content: str
    tokens_used: int = 0
    latency_ms: float = 0.0
    provider: str = "mock"
    model: str = "mock"


class LLMClient:
    """Unified async/sync LLM client supporting Ollama, vLLM, OpenAI-compatible APIs, and test mock."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    def _extract_json(self, raw: str) -> dict[str, Any]:
        """Extract JSON object from raw model output, handling markdown fences."""
        text = raw.strip()
        fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
        if fence:
            text = fence.group(1)
        else:
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1 and end > start:
                text = text[start : end + 1]
        return json.loads(text)

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        provider = self.settings.llm_provider
        temp = self.settings.llm_temperature if temperature is None else temperature
        start = time.perf_counter()

        if provider == "mock":
            # Deterministic lightweight heuristic response for offline testing
            tokens = max(20, (len(system_prompt) + len(user_prompt)) // 6)
            return LLMResponse(
                content="{}",
                tokens_used=tokens,
                latency_ms=(time.perf_counter() - start) * 1000,
                provider="mock",
                model="mock-deterministic",
            )

        url = f"{self.settings.llm_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.llm_api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "temperature": temp,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_err: Exception | None = None
        for attempt in range(self.settings.llm_max_retries + 1):
            try:
                async with httpx.AsyncClient(
                    timeout=self.settings.llm_timeout_seconds
                ) as client:
                    resp = await client.post(url, headers=headers, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                tokens = int(usage.get("total_tokens", 0)) or (
                    len(system_prompt + user_prompt + content) // 4
                )
                return LLMResponse(
                    content=content,
                    tokens_used=tokens,
                    latency_ms=(time.perf_counter() - start) * 1000,
                    provider=provider,
                    model=self.settings.llm_model,
                )
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                logger.warning(
                    "LLM request attempt failed",
                    extra={"extra_fields": {"attempt": attempt + 1, "error": str(exc)}},
                )
        raise RuntimeError(f"LLM completion failed after retries: {last_err}")

    async def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        temperature: float | None = None,
    ) -> tuple[T | None, int, str | None]:
        """Request structured JSON validated against a Pydantic schema."""
        resp = await self.complete(
            system_prompt=system_prompt
            + "\nRespond ONLY with valid JSON matching the requested schema.",
            user_prompt=user_prompt,
            temperature=temperature,
            json_mode=True,
        )
        if self.settings.llm_provider == "mock":
            return None, resp.tokens_used, None
        try:
            parsed = self._extract_json(resp.content)
            return schema.model_validate(parsed), resp.tokens_used, None
        except Exception as exc:  # noqa: BLE001
            return None, resp.tokens_used, f"Schema validation error: {exc}"
