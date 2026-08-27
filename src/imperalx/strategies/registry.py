"""Strategy registry.

Two registration routes, both supported deliberately:

* **Config-driven** (the documented path) — ``configs/strategies.yaml`` names a
  module and class; :func:`load_from_config` imports it.  A teammate adds a
  strategy by adding a file and a YAML block, with no Python edited anywhere
  else.
* **Decorator** (``@register``) — for tests and quick experiments.

The registry is where a broken plugin is caught: an import failure, a missing
class, a class that is not a :class:`Strategy`, or a key that collides with an
existing one all raise :class:`StrategyRegistrationError` at load time.  A
strategy that fails to load is never silently skipped — the whole point of a
registry is that ``imperalx strategy list`` tells the truth.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterator
from typing import TypeVar

from imperalx.config import AppConfig, StrategySpec
from imperalx.errors import StrategyRegistrationError
from imperalx.logging import get_logger
from imperalx.strategies.base import Strategy

log = get_logger("strategies.registry")

T = TypeVar("T", bound=type[Strategy])

_DECORATED: dict[str, type[Strategy]] = {}


def register(key: str) -> Callable[[T], T]:
    """Class decorator for out-of-config registration."""

    def wrap(cls: T) -> T:
        if key in _DECORATED and _DECORATED[key] is not cls:
            raise StrategyRegistrationError("duplicate strategy key", key=key)
        cls.key = key
        _DECORATED[key] = cls
        return cls

    return wrap


class StrategyRegistry:
    """Holds the live strategy instances for one configuration."""

    def __init__(self) -> None:
        self._strategies: dict[str, Strategy] = {}
        self._specs: dict[str, StrategySpec] = {}
        self._failures: dict[str, str] = {}

    # ---- population -----------------------------------------------------

    def add(self, key: str, strategy: Strategy, spec: StrategySpec) -> None:
        if key in self._strategies:
            raise StrategyRegistrationError("strategy key already registered", key=key)
        if not isinstance(strategy, Strategy):
            raise StrategyRegistrationError(
                "registered object is not a Strategy", key=key, got=type(strategy).__name__
            )
        strategy.key = key
        self._strategies[key] = strategy
        self._specs[key] = spec

    def record_failure(self, key: str, reason: str) -> None:
        self._failures[key] = reason

    # ---- access ---------------------------------------------------------

    def get(self, key: str) -> Strategy:
        try:
            return self._strategies[key]
        except KeyError as exc:
            raise StrategyRegistrationError(
                "unknown strategy", key=key, available=sorted(self._strategies)
            ) from exc

    def spec(self, key: str) -> StrategySpec:
        try:
            return self._specs[key]
        except KeyError as exc:
            raise StrategyRegistrationError("unknown strategy", key=key) from exc

    @property
    def keys(self) -> list[str]:
        return sorted(self._strategies)

    @property
    def failures(self) -> dict[str, str]:
        """Strategies that were configured but could not be loaded."""
        return dict(self._failures)

    def all(self) -> list[Strategy]:
        return [self._strategies[k] for k in self.keys]

    def __len__(self) -> int:
        return len(self._strategies)

    def __contains__(self, key: object) -> bool:
        return key in self._strategies

    def __iter__(self) -> Iterator[Strategy]:
        return iter(self.all())

    def describe(self) -> list[dict[str, object]]:
        """Table backing ``imperalx strategy list``."""
        rows: list[dict[str, object]] = []
        for key in self.keys:
            spec = self._specs[key]
            rows.append(
                {
                    "key": key,
                    "class": spec.class_,
                    "module": spec.module,
                    "enabled": spec.enabled,
                    "direction": self._strategies[key].direction,
                    "thesis": spec.thesis,
                    "regimes": {
                        "volatility": list(spec.regimes.volatility),
                        "trend": list(spec.regimes.trend),
                        "market_condition": list(spec.regimes.market_condition),
                        "event": list(spec.regimes.event),
                    },
                    "params": dict(spec.params),
                    "status": "loaded",
                }
            )
        for key, reason in sorted(self._failures.items()):
            rows.append({"key": key, "status": "FAILED", "error": reason})
        return rows


def load_from_config(config: AppConfig, *, strict: bool = True) -> StrategyRegistry:
    """Instantiate every enabled strategy named in ``configs/strategies.yaml``.

    ``strict=True`` (the default, and what the CLI uses) re-raises the first
    failure.  ``strict=False`` records failures and continues, which is only
    appropriate for the dashboard, where showing four working strategies plus a
    visible error beats showing nothing.
    """
    registry = StrategyRegistry()

    for key, spec in config.enabled_strategies().items():
        try:
            module = importlib.import_module(spec.module)
        except ImportError as exc:
            reason = f"cannot import module '{spec.module}': {exc}"
            registry.record_failure(key, reason)
            if strict:
                raise StrategyRegistrationError(reason, key=key, module=spec.module) from exc
            log.error("strategy module import failed", key=key, module=spec.module, error=str(exc))
            continue

        cls = getattr(module, spec.class_, None)
        if cls is None:
            reason = f"module '{spec.module}' has no class '{spec.class_}'"
            registry.record_failure(key, reason)
            if strict:
                raise StrategyRegistrationError(reason, key=key)
            log.error("strategy class missing", key=key, cls=spec.class_)
            continue

        if not (isinstance(cls, type) and issubclass(cls, Strategy)):
            reason = f"'{spec.class_}' is not a Strategy subclass"
            registry.record_failure(key, reason)
            if strict:
                raise StrategyRegistrationError(reason, key=key)
            log.error("strategy class is not a Strategy", key=key, cls=spec.class_)
            continue

        try:
            instance = cls(spec, config)
        except Exception as exc:  # noqa: BLE001 - surfaced, never swallowed
            reason = f"constructor raised {type(exc).__name__}: {exc}"
            registry.record_failure(key, reason)
            if strict:
                raise StrategyRegistrationError(reason, key=key) from exc
            log.exception("strategy construction failed", key=key)
            continue

        registry.add(key, instance, spec)
        log.debug("strategy registered", key=key, cls=spec.class_)

    log.info("strategy registry loaded", loaded=len(registry), failed=len(registry.failures))
    return registry


def decorated_strategies() -> dict[str, type[Strategy]]:
    """Everything registered via :func:`register` (tests and experiments)."""
    return dict(_DECORATED)


__all__ = ["StrategyRegistry", "decorated_strategies", "load_from_config", "register"]
