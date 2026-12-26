"""OpenKodo provider profile for Hermes Agent.

OpenKodo exposes an OpenAI-compatible Chat Completions API at
``https://api.openkodo.ai/v1``.  Registering this profile means a user only
needs an OpenKodo API key: the endpoint, auth registry row, model picker
entry, and model metadata come from the profile rather than a manually
configured custom endpoint.

The public ``GET /v1/models`` response carries each model's context window
and accepted reasoning-effort levels.  Those values are cached in-process and
used for context-window resolution and reasoning clamping.
"""

from __future__ import annotations

import json
import logging
import threading
import urllib.request
from typing import Any

from agent.reasoning_effort import (
    OPENAI_COMPAT_WIRE_EFFORTS,
    clamp_effort,
    requested_effort,
)
from hermes_cli.version_info import hermes_user_agent
from providers import register_provider
from providers.base import ProviderProfile

logger = logging.getLogger(__name__)

OPENKODO_BASE_URL = "https://api.openkodo.ai/v1"
OPENKODO_SIGNUP_URL = "https://openkodo.ai/login"

# base_url -> {model_id -> metadata}.  The catalog is account-agnostic and
# public, so a single per-process cache is enough.  The lock also keeps a
# cold-start burst from issuing duplicate /models requests.
_CATALOG_LOCK = threading.Lock()
_CATALOGS: dict[str, dict[str, dict[str, Any]]] = {}


def _normalize_base_url(value: str | None) -> str:
    return (value or OPENKODO_BASE_URL).strip().rstrip("/")


def _normalize_efforts(raw: Any) -> tuple[str, ...]:
    """Keep effort levels Hermes understands, preserving catalog order."""
    if not isinstance(raw, (list, tuple)):
        return ()
    seen: set[str] = set()
    levels: list[str] = []
    for item in raw:
        level = str(item or "").strip().lower()
        if level in OPENAI_COMPAT_WIRE_EFFORTS and level not in seen:
            seen.add(level)
            levels.append(level)
    return tuple(levels)


def _parse_catalog(items: Any) -> dict[str, dict[str, Any]]:
    """Turn OpenKodo's rich ``/v1/models`` payload into per-model metadata.

    Chat models that advertise tool calling get ``agentic=True``; video/image
    rows (no ``tools`` parameter, or generation-only metadata) are retained in
    the cache but excluded from the agent's model picker.
    """
    if not isinstance(items, list):
        return {}
    from hermes_cli.chat_catalog import catalog_item_is_generation

    entries: dict[str, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        model_id = str(item.get("id") or "").strip()
        if not model_id:
            continue
        supported_parameters = item.get("supported_parameters")
        has_tool_param = (
            "tools" in supported_parameters
            if isinstance(supported_parameters, list)
            else True  # fail open when a catalog row omits the field
        )
        reasoning = item.get("reasoning") if isinstance(item.get("reasoning"), dict) else {}
        reasoning_efforts = _normalize_efforts(
            item.get("reasoning_efforts")
            or reasoning.get("efforts")
            or ()
        )
        reasoning_supported = reasoning.get("supported")
        if reasoning_supported is False:
            reasoning_efforts = ()
        elif (
            reasoning_supported is None
            and reasoning_efforts == ()
            and isinstance(supported_parameters, list)
            and "reasoning" not in supported_parameters
            and "reasoning_effort" not in supported_parameters
        ):
            reasoning_efforts = ()

        context_length = item.get("context_length")
        if not isinstance(context_length, int) or context_length <= 0:
            context_length = None

        entries[model_id] = {
            "context_length": context_length,
            "reasoning_efforts": reasoning_efforts,
            "agentic": bool(has_tool_param and not catalog_item_is_generation(item)),
        }
    return entries


def _request_catalog(base_url: str, api_key: str | None, timeout: float) -> dict[str, dict[str, Any]] | None:
    url = f"{base_url}/models"
    req = urllib.request.Request(url, method="GET")
    req.add_header("Accept", "application/json")
    req.add_header("User-Agent", hermes_user_agent("HermesAgent"))
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        from hermes_cli.urllib_security import open_credentialed_url

        with open_credentialed_url(req, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        items = payload.get("data") if isinstance(payload, dict) else None
        return _parse_catalog(items)
    except Exception as exc:  # noqa: BLE001 - catalog fetch must fail open
        logger.debug("openkodo: model catalog fetch failed for %s: %s", url, exc)
        return None


def _load_catalog(
    base_url: str,
    api_key: str | None = None,
    timeout: float = 8.0,
    *,
    refresh: bool = False,
) -> dict[str, dict[str, Any]] | None:
    base = _normalize_base_url(base_url)
    with _CATALOG_LOCK:
        cached = _CATALOGS.get(base)
        if cached is not None and not refresh:
            return cached
        fetched = _request_catalog(base, api_key, timeout)
        if fetched is not None:
            _CATALOGS[base] = fetched
            return fetched
        return cached


class OpenKodoProfile(ProviderProfile):
    """OpenKodo — built-in OpenAI-compatible endpoint plus catalog metadata."""

    def _cached_meta(self, model: str | None, *, base_url: str | None = None) -> dict[str, Any] | None:
        if not model:
            return None
        base = _normalize_base_url(base_url or self.base_url)
        with _CATALOG_LOCK:
            catalog = _CATALOGS.get(base)
            catalogs = [catalog] if catalog is not None else list(_CATALOGS.values())
        lowered = model.strip().lower()
        for current in catalogs:
            meta = current.get(model)
            if meta is not None:
                return meta
            meta = next((m for mid, m in current.items() if mid.lower() == lowered), None)
            if meta is not None:
                return meta
        return None

    # ── Model catalog ────────────────────────────────────────────────
    def fetch_models(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 8.0,
    ) -> list[str] | None:
        catalog = _load_catalog(
            base_url or self.base_url,
            api_key=api_key,
            timeout=timeout,
            refresh=True,
        )
        if not catalog:
            return None
        # Only models that advertise tool calling belong in an agent picker.
        return [model_id for model_id, meta in catalog.items() if meta.get("agentic")]

    def invalidate_catalog_cache(self) -> None:
        base = _normalize_base_url(self.base_url)
        with _CATALOG_LOCK:
            _CATALOGS.pop(base, None)

    def live_context_length(
        self, model: str, *, api_key: str = "", base_url: str = ""
    ) -> int | None:
        catalog = _load_catalog(
            base_url or self.base_url,
            api_key=api_key or None,
            timeout=5.0,
        )
        if not catalog:
            return None
        meta = catalog.get(model)
        if meta is None:
            lowered = model.strip().lower()
            meta = next((m for mid, m in catalog.items() if mid.lower() == lowered), None)
        if meta is None:
            return None
        return meta.get("context_length")

    def get_model_context_length(self, model: str) -> int | None:
        """Cache-only context bound (hot path; no network)."""
        meta = self._cached_meta(model)
        return meta.get("context_length") if meta else None

    # ── Reasoning ──────────────────────────────────────────────────
    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
        """Cache-only effort vocabulary published by OpenKodo's /v1/models."""
        meta = self._cached_meta(model)
        if meta is None:
            return None
        return tuple(meta.get("reasoning_efforts") or ())

    def build_api_kwargs_extras(
        self,
        *,
        reasoning_config: dict | None = None,
        model: str | None = None,
        **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Map Hermes reasoning controls onto OpenKodo's Chat Completions wire.

        OpenKodo accepts a top-level ``reasoning_effort`` and the documented
        ``thinking: {"type": "disabled"}`` switch.  When the live catalog has
        a model's accepted effort levels, requested efforts are clamped to
        that model's own vocabulary.
        """
        if not isinstance(reasoning_config, dict):
            return {}, {}
        # The transport passes the request's base_url here; use it so a
        # model.base_url relay sees the catalog fetched for that endpoint.
        meta = self._cached_meta(model, base_url=context.get("base_url"))
        if meta is None:
            supported = None
        else:
            supported = tuple(meta.get("reasoning_efforts") or ())
        if supported == ():
            return {}, {}  # model has no reasoning capability
        if reasoning_config.get("enabled") is False:
            return {"thinking": {"type": "disabled"}}, {}
        effort = requested_effort(reasoning_config)
        if not effort:
            return {}, {}
        if effort in {"none", "false", "disabled"}:
            return {"thinking": {"type": "disabled"}}, {}
        vocabulary = supported or OPENAI_COMPAT_WIRE_EFFORTS
        clamped = clamp_effort(effort, vocabulary)
        if not clamped or (supported and clamped not in supported):
            return {}, {}
        if clamped == "none":
            return {"thinking": {"type": "disabled"}}, {}
        return {}, {"reasoning_effort": clamped}


openkodo = OpenKodoProfile(
    name="openkodo",
    aliases=("open-kodo",),
    display_name="OpenKodo",
    description="OpenKodo — Claude, GPT, DeepSeek and GLM in one subscription",
    signup_url=OPENKODO_SIGNUP_URL,
    env_vars=("OPENKODO_API_KEY", "OPENKODO_KEY"),
    base_url=OPENKODO_BASE_URL,
    hostnames=("api.openkodo.ai",),
    auth_type="api_key",
    fallback_models=(
        "deepseek-v4.1-flash-1214",
        "deepseek-v4-pro-0813",
        "glm-5.3",
        "glm-5.3-flash",
        "hy4-flash",
        "claude-sonnet-5-6",
    ),
)

register_provider(openkodo)
