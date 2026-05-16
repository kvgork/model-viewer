"""Optional, opt-in connectors for specific model families.

Importing this package is always safe. Each submodule defers heavy imports
(lerobot, transformers, etc.) until its ``attach_*`` helper is actually called.
"""


class ConnectorUnavailable(RuntimeError):
    """Raised when a connector cannot import its required heavy deps."""


class WatchPathError(RuntimeError):
    """Raised when a connector's declared watch paths do not exist on the module."""

    def __init__(self, missing: list[str]) -> None:
        self.missing = missing
        super().__init__(
            f"Watch paths not found on module: {missing}. "
            "Did the upstream library change its attribute layout?"
        )


__all__ = ["ConnectorUnavailable", "WatchPathError"]
