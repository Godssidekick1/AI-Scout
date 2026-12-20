"""
LLM Access Layer
================
Every Gemini call in the pipeline goes through this module, which gives us in one place:

- one shared client per (model, temperature) instead of a new client per call
- schema-first structured output (`with_structured_output` bound to a pydantic model),
  so there is no "please return JSON" prompting and no Markdown-fence stripping
- retries with exponential backoff + jitter on errors, timeouts and invalid output
- a response cache keyed by a hash of (model, schema, messages)
- token / latency / cost accounting into the run trace

Tests replace `structured` / `get_chat_model` with fakes, so no network is needed.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
import re
import time
from collections import deque
from typing import Awaitable, Callable, Deque, Dict, List, Optional, Tuple, Type, TypeVar

from langchain_core.messages import AIMessage, BaseMessage
from pydantic import BaseModel

from config import settings
from core.tracing import current_trace
from data_sources.data_cache import DataCache

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
R = TypeVar("R")


class LLMError(RuntimeError):
    """Raised when an LLM step fails after all retries."""


_models: Dict[Tuple[str, float, int], object] = {}
_cache: Optional[DataCache] = None


def get_chat_model(model: Optional[str] = None, temperature: float = 0.2):
    """Shared Gemini chat client. Retries are handled here, not by the SDK."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    model = model or settings.GEMINI_MODEL
    try:
        loop_id = id(asyncio.get_running_loop())   # async clients are bound to one event loop
    except RuntimeError:
        loop_id = 0
    key = (model, temperature, loop_id)
    if key not in _models:
        _models[key] = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=temperature,
            timeout=settings.LLM_TIMEOUT_S,
            max_retries=0,
        )
    return _models[key]


def _llm_cache() -> DataCache:
    global _cache
    if _cache is None:
        _cache = DataCache(cache_dir=settings.CACHE_DIR, ttl_hours=settings.CACHE_TTL_HOURS)
    return _cache


class RateLimiter:
    """At most `per_minute` calls in any sliding window of `window_s` seconds. Waits instead of
    failing, so a run on the free tier slows down a little rather than hitting 429s."""

    def __init__(self, per_minute: int, window_s: float = 60.0):
        self.per_minute = per_minute
        self.window_s = window_s
        self.calls: Deque[float] = deque()
        self.lock = asyncio.Lock()

    async def acquire(self) -> float:
        """Take a slot; returns the seconds waited."""
        if self.per_minute <= 0:
            return 0.0
        waited = 0.0
        async with self.lock:
            while True:
                now = time.monotonic()
                while self.calls and now - self.calls[0] >= self.window_s:
                    self.calls.popleft()
                if len(self.calls) < self.per_minute:
                    self.calls.append(now)
                    return waited
                pause = self.window_s - (now - self.calls[0]) + 0.05
                waited += pause
                await asyncio.sleep(pause)


_limiters: Dict[Tuple[str, int], RateLimiter] = {}


def rate_limiter(model: Optional[str]) -> RateLimiter:
    """One limiter per model (the free-tier limit is per model) and per event loop."""
    try:
        loop_id = id(asyncio.get_running_loop())
    except RuntimeError:
        loop_id = 0
    key = (model or settings.GEMINI_MODEL, loop_id)
    lim = _limiters.get(key)
    if lim is None or lim.per_minute != settings.LLM_REQUESTS_PER_MINUTE:
        lim = _limiters[key] = RateLimiter(settings.LLM_REQUESTS_PER_MINUTE)
    return lim


_RETRY_IN = re.compile(r"retry in ([\d.]+)\s*s|retryDelay'?\"?:\s*'?\"?([\d.]+)s", re.IGNORECASE)


def suggested_retry_delay(text: str) -> Optional[float]:
    """The wait Gemini asks for on a per-minute 429 ('Please retry in 33.2s' / retryDelay '33s')."""
    m = _RETRY_IN.search(text or "")
    if not m:
        return None
    return float(m.group(1) or m.group(2))


async def with_retries(fn: Callable[[], Awaitable[R]], what: str,
                       attempts: Optional[int] = None, model: Optional[str] = None) -> Tuple[R, int]:
    """Run `fn` with exponential backoff + jitter. Returns (result, attempts_used).
    With `model`, each attempt is paced by that model's rate limiter, and a 429 that says how long
    to wait is waited out (up to LLM_MAX_RATE_WAIT_S) instead of the short backoff."""
    attempts = attempts or settings.LLM_MAX_RETRIES
    last: Optional[BaseException] = None
    for i in range(1, attempts + 1):
        try:
            if model is not None:
                await rate_limiter(model).acquire()
            return await asyncio.wait_for(fn(), timeout=settings.LLM_TIMEOUT_S), i
        except (AttributeError, ImportError, TypeError, NameError) as e:
            # a broken or outdated install, or a code bug: retrying cannot help
            raise LLMError(f"{what} cannot run ({type(e).__name__}: {e}). This is an environment problem, "
                           "not a network one: try  pip install -U -r requirements.txt") from e
        except Exception as e:  # noqa: BLE001 - network, rate limits, timeouts: worth retrying
            text = str(e)
            if "RESOURCE_EXHAUSTED" in text and ("PerDay" in text or "per day" in text.lower()):
                # a daily quota resets in hours: retrying in seconds only burns time
                raise LLMError(f"{what}: Gemini daily quota used up (free tier allows about 20 requests a day "
                               "per model); it resets within 24 hours") from e
            if "NOT_FOUND" in text or "404" in text.split("(")[0] or "is not found" in text:
                raise LLMError(f"{what}: model not available to this key ({text[:200]})") from e
            last = e
            if i == attempts:
                break
            delay = min(8.0, 0.5 * 2 ** (i - 1)) + random.uniform(0, 0.25)
            asked = suggested_retry_delay(text) if ("RESOURCE_EXHAUSTED" in text or "429" in text) else None
            if asked is not None:
                delay = min(asked, settings.LLM_MAX_RATE_WAIT_S) + random.uniform(0.2, 1.0)
            logger.warning("%s failed (attempt %d/%d): %s; retrying in %.1fs", what, i, attempts, e, delay)
            await asyncio.sleep(delay)
    raise LLMError(f"{what} failed after {attempts} attempts: {last}") from last


def _usage(msg: Optional[BaseMessage]) -> Tuple[int, int]:
    meta = getattr(msg, "usage_metadata", None) or {}
    return int(meta.get("input_tokens", 0)), int(meta.get("output_tokens", 0))


def _cache_key(model: str, schema: Type[BaseModel], messages: List[BaseMessage]) -> str:
    payload = json.dumps({
        "model": model,
        "schema": schema.model_json_schema(),
        "messages": [(m.type, m.content) for m in messages],
    }, sort_keys=True, default=str)
    return "llm:" + hashlib.sha256(payload.encode()).hexdigest()


async def structured(schema: Type[T], messages: List[BaseMessage], *, name: str,
                     model: Optional[str] = None, temperature: float = 0.2) -> T:
    """Call Gemini and get back a validated instance of `schema`."""
    model = model or settings.GEMINI_MODEL
    trace = current_trace()

    key = _cache_key(model, schema, messages)
    if settings.LLM_CACHE:
        hit = _llm_cache().get(key)
        if hit is not None:
            trace.record_llm(name, model, 0, 0, 0.0, cached=True)
            return schema.model_validate(hit)

    runnable = get_chat_model(model, temperature).with_structured_output(schema, include_raw=True)

    async def call():
        out = await runnable.ainvoke(messages)
        if out.get("parsing_error") or out.get("parsed") is None:
            raise ValueError(f"invalid structured output: {out.get('parsing_error')}")
        return out

    t0 = time.perf_counter()
    try:
        out, used = await with_retries(call, name, model=model)
    except LLMError as e:
        # a model closed to this key (gemini-2.5-flash-lite for new keys, Dec 2026): use the main model
        if "not available to this key" not in str(e) or model == settings.GEMINI_MODEL:
            raise
        logger.warning("%s: %s is not available to this key; using %s", name, model, settings.GEMINI_MODEL)
        return await structured(schema, messages, name=name, model=settings.GEMINI_MODEL, temperature=temperature)
    tin, tout = _usage(out.get("raw"))
    trace.record_llm(name, model, tin, tout, (time.perf_counter() - t0) * 1000, attempts=used)

    parsed = out["parsed"]
    result = parsed if isinstance(parsed, schema) else schema.model_validate(parsed)
    if settings.LLM_CACHE:
        _llm_cache().set(key, result.model_dump(mode="json"))
    return result


async def invoke_with_tools(bound_model, messages: List[BaseMessage], *, name: str,
                            model: Optional[str] = None) -> AIMessage:
    """One turn of a tool-calling conversation, with retries and accounting."""
    model = model or settings.GEMINI_MODEL
    t0 = time.perf_counter()
    msg, used = await with_retries(lambda: bound_model.ainvoke(messages), name, model=model)
    tin, tout = _usage(msg)
    current_trace().record_llm(name, model, tin, tout, (time.perf_counter() - t0) * 1000, attempts=used)
    return msg
