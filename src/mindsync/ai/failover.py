"""Bounded live-provider failover. No mock substitution or validation bypass.

Only availability failures trigger a second provider. Each receives the exact
same permission-filtered messages and schema. Shared state contains cooldowns
only, never conversations, context, or API keys.
"""
from __future__ import annotations

import asyncio
import hashlib
import math
import threading
import time
from collections import OrderedDict
from dataclasses import replace

from .model import GroqChatModel, ProviderError

AVAILABILITY_ERRORS = frozenset({
    "rate_limited", "provider_timeout", "provider_overloaded",
    "network_failure", "provider_failure",
})


class ProviderCooldowns:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.entries = OrderedDict()
        self.lock = threading.Lock()

    @staticmethod
    def key(settings):
        identity = f"{settings.base_url}\0{settings.model}\0{settings.api_key}"
        return hashlib.sha256(identity.encode()).hexdigest()

    def remaining(self, settings):
        with self.lock:
            until, code = self.entries.get(self.key(settings), (0, None))
            return max(0, until - self.clock()), code

    def record(self, settings, error):
        delay = error.retry_after_seconds
        if not isinstance(delay, (int, float)) or not math.isfinite(delay) or delay < 0:
            delay = 60 if error.code == "rate_limited" else 10
        # This is a local retry cooldown, not a claim about the quota reset time.
        with self.lock:
            key = self.key(settings)
            self.entries[key] = (self.clock() + max(1, delay), error.code)
            self.entries.move_to_end(key)
            while len(self.entries) > 128:
                self.entries.popitem(last=False)


COOLDOWNS = ProviderCooldowns()


def provider_model(settings):
    if settings.provider == "gemini":
        from .gemini import GeminiChatModel
        return GeminiChatModel(settings)
    return GroqChatModel(settings)


class FailoverChatModel:
    is_mock = False

    def __init__(self, primary, secondary, *, factory=provider_model, cooldowns=None, short_rate_retry=False):
        if primary.mock or secondary.mock or primary.provider == secondary.provider:
            raise ProviderError("invalid_failover_providers")
        self.settings = primary
        self.secondary = secondary
        self.factory = factory
        self.short_rate_retry = short_rate_retry
        self.cooldowns = COOLDOWNS if cooldowns is None else cooldowns
        self.last_provider_attempts = []
        self.served_by = None

    @property
    def configuration(self):
        # Stable configuration is used for session identity. Actual provider is
        # recorded separately so a successful fallback cannot change thread IDs.
        return {**self.settings.public(), "failover_enabled": True,
                "fallback": self.secondary.public(), "short_rate_retry": self.short_rate_retry}

    async def ainvoke(self, messages, tools):
        raise ProviderError("failover_requires_guided_workflow")

    async def afinalize(self, messages, schema):
        self.last_provider_attempts = []
        self.served_by = None
        deadline = time.monotonic() + self.settings.timeout_seconds
        last_error = ProviderError("provider_failure")
        for index, settings in enumerate((self.settings, self.secondary)):
            identity = {"provider": settings.provider, "model": settings.model}
            wait, reason = self.cooldowns.remaining(settings)
            if wait:
                self.last_provider_attempts.append({**identity, "status": "skipped",
                    "error": reason, "cooldown_remaining_seconds": round(wait, 2)})
                last_error = ProviderError(reason, retry_after_seconds=wait)
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ProviderError("provider_timeout")
            # Reserve half of the total deadline for the fallback. Disable each
            # adapter's internal retry, except one short rate-limit wait explicitly
            # enabled by the adaptive workflow. The overall deadline still applies.
            budget = min(remaining, self.settings.timeout_seconds / 2) if index == 0 else remaining
            started = time.monotonic()
            try:
                model = self.factory(replace(settings, timeout_seconds=budget,
                    max_attempts=2 if index == 0 and self.short_rate_retry else 1))
                result = await asyncio.wait_for(model.afinalize(messages, schema), budget)
            except asyncio.TimeoutError:
                last_error = ProviderError("provider_timeout")
            except ProviderError as exc:
                last_error = exc
            else:
                self.served_by = identity
                self.last_provider_attempts.append({**identity, "status": "ok",
                    "fallback": bool(index), "adapter_attempts": getattr(model, "last_provider_attempts", []), "latency_ms": round((time.monotonic()-started)*1000, 2)})
                return result
            self.last_provider_attempts.append({**identity, "status": "error",
                "error": last_error.code, "retry_after_seconds": last_error.retry_after_seconds,
                "adapter_attempts": getattr(model, "last_provider_attempts", []),
                "latency_ms": round((time.monotonic()-started)*1000, 2)})
            if last_error.code not in AVAILABILITY_ERRORS:
                raise last_error
            self.cooldowns.record(settings, last_error)
        raise last_error
