"""Factory for CAM strategies.

Strategies self-register via the ``@CAMFactory.register`` decorator, so new
methods can be added without touching the engine, the API or the CLI.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from app.services.explainability.base import CAMStrategy, CamConfig

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)


class CAMFactory:
    """Registry that maps method names to strategy classes."""

    _registry: dict[str, type[CAMStrategy]] = {}

    @classmethod
    def register(cls, name: str) -> "Callable[[type[CAMStrategy]], type[CAMStrategy]]":
        """Class decorator registering a strategy under one or more aliases."""

        def _decorator(strategy_cls: type[CAMStrategy]) -> type[CAMStrategy]:
            if name in cls._registry:
                logger.warning("Overriding registered CAM strategy '%s'", name)
            cls._registry[name] = strategy_cls
            return strategy_cls

        return _decorator

    @classmethod
    def create(
        cls,
        method: str,
        model: nn.Module,
        target_layer: str | nn.Module | None = None,
        device: torch.device | None = None,
        config_override: CamConfig | None = None,
    ) -> CAMStrategy:
        """Instantiate the strategy registered under ``method``."""
        key = method.strip().lower()
        if key not in cls._registry:
            available = ", ".join(sorted(cls._registry))
            raise ValueError(f"Unknown explainability method '{method}'. Available: {available}")
        strategy_cls = cls._registry[key]
        return strategy_cls(
            model=model,
            target_layer=target_layer,
            device=device,
            config_override=config_override,
        )

    @classmethod
    def available(cls) -> list[str]:
        """Names of all registered strategies."""
        return sorted(cls._registry)
