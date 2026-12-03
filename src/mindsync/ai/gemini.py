"""Gemini's native structured generation API; credentials never enter messages."""
import json
import asyncio
import time
import math
import httpx
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from .model import GroqChatModel, ProviderError


class GeminiChatModel(GroqChatModel):
    def __init__(self, settings, *, transport=None):
        self.settings = settings
        self.transport = transport

    async def ainvoke(self, messages, tools):
        raise ProviderError("gemini_requires_guided_workflow")

    async def _invoke(self, runnable, messages):
        deadline = time.monotonic() + self.settings.timeout_seconds
        self.last_provider_attempts = []
        for attempt in range(self.settings.max_attempts):
            try:
                result = await asyncio.wait_for(self._invoke_once(runnable, messages),
                                                min(25 if self.settings.max_attempts > 1 else self.settings.timeout_seconds,
                                                    max(.01, deadline - time.monotonic())))
                self.last_provider_attempts.append({"status": "ok"})
                return result
            except asyncio.TimeoutError:
                error = ProviderError("provider_timeout")
            except ProviderError as exc:
                error = exc
            self.last_provider_attempts.append({"status": "error", "error": error.code})
            if (attempt + 1 >= self.settings.max_attempts or error.code not in {"provider_timeout", "provider_overloaded", "network_failure"}
                    or deadline - time.monotonic() < 3):
                raise error
            self.last_provider_attempts[-1]["retry_wait_seconds"] = .5
            await asyncio.sleep(.5)

    async def afinalize(self, messages, schema):
        model = self

        class Request:
            async def ainvoke(self, ignored, config=None):
                return await model._generate(messages, schema)

        return await self._invoke(Request(), messages)

    async def _generate(self, messages, schema):
        # This adapter intentionally supports guided synthesis only. Do not drop
        # tool messages or pretend native autonomous function calls were executed.
        if any(not isinstance(m, (SystemMessage, HumanMessage)) for m in messages):
            raise ProviderError("unsupported_model_message")
        config = {"temperature": 0.2, "maxOutputTokens": 4096,
                  "responseMimeType": "application/json", "responseJsonSchema": schema}
        if self.settings.model.startswith(("gemini-3", "gemini-4")):
            config["thinkingConfig"] = {"thinkingLevel": "LOW"}
        body = {
            "systemInstruction": {"parts": [{"text": "\n\n".join(m.content for m in messages if isinstance(m, SystemMessage))}]},
            "contents": [{"role": "user", "parts": [{"text": m.content}]} for m in messages if isinstance(m, HumanMessage)],
            "generationConfig": config,
        }
        async with httpx.AsyncClient(timeout=self.settings.timeout_seconds, transport=self.transport) as client:
            response = await client.post(
                f"{self.settings.base_url}/models/{self.settings.model}:generateContent",
                headers={"x-goog-api-key": self.settings.api_key}, json=body)
        if response.status_code != 200:
            code = {400: "model_or_tool_schema_rejected", 401: "authentication_failed",
                    403: "authentication_failed", 404: "model_or_tool_schema_rejected",
                    429: "rate_limited", 503: "provider_overloaded"}.get(response.status_code, "provider_failure")
            delay = None
            if code == "rate_limited":
                try:
                    values = [response.headers.get("retry-after", "")]
                    values += [d.get("retryDelay", "").removesuffix("s")
                               for d in response.json().get("error", {}).get("details", [])
                               if d.get("@type", "").endswith("google.rpc.RetryInfo")]
                    delays = []
                    for value in values:
                        try:
                            seconds = float(value)
                            if math.isfinite(seconds) and seconds >= 0:
                                delays.append(seconds)
                        except (ValueError, TypeError):
                            pass
                    delay = max(delays, default=None)
                except (ValueError, TypeError, AttributeError):
                    pass
            raise ProviderError(code, retry_after_seconds=delay)
        data = response.json()
        candidates = data.get("candidates", [])
        if not candidates:
            raise ProviderError("provider_content_blocked")
        candidate = candidates[0]
        if candidate.get("finishReason") not in (None, "STOP"):
            raise ProviderError("incomplete_model_response")
        # Thought parts and opaque metadata are never returned or checkpointed.
        content = "".join(p.get("text", "") for p in candidate.get("content", {}).get("parts", []) if not p.get("thought"))
        try:
            json.loads(content)
        except (ValueError, TypeError):
            raise ProviderError("invalid_structured_generation") from None
        return AIMessage(content=content)

    @property
    def configuration(self):
        return {**self.settings.public(), "temperature": 0.2,
                "generation_options": {"thinking_level": "low", "max_output_tokens": 4096}}
