"""WatchPath — fnmatch-style glob matcher for ``nn.Module.named_modules()`` paths.

Supported patterns:
    - exact: ``model.encoder.layers.0.self_attn``
    - glob:  ``*.encoder.layers.*.self_attn``
    - prefix: ``encoder.*``

Tokens are separated by ``.``. ``*`` matches a single segment; ``**`` matches
zero or more segments (recursive).
"""

from __future__ import annotations

import re
from dataclasses import dataclass


def _pattern_to_regex(pattern: str) -> re.Pattern[str]:
    """Translate a dotted glob to a regex.

    ``*`` → one segment (no dots). ``**`` → any number of segments.
    Everything else is escaped.
    """
    parts: list[str] = []
    tokens = pattern.split(".")
    for tok in tokens:
        if tok == "**":
            parts.append("(?:.*)")
        elif "*" in tok:
            # Glob within segment: escape then swap * → [^.]*
            esc = re.escape(tok).replace(r"\*", "[^.]*")
            parts.append(esc)
        else:
            parts.append(re.escape(tok))
    # Join with optional trailing dot consumption to make ** match dot boundaries
    # cleanly. Simpler: pattern crosses dots only via **.
    joined = r"\.".join(parts)
    # Collapse repeated escaped dots from `**` handling
    joined = joined.replace(r"(?:.*)\.", "(?:.*\\.|)")
    return re.compile(f"^{joined}$")


@dataclass(frozen=True)
class WatchPath:
    """A single glob pattern matchable against ``named_modules()`` paths."""

    pattern: str
    _regex: re.Pattern[str]

    @classmethod
    def parse(cls, pattern: str) -> WatchPath:
        return cls(pattern=pattern, _regex=_pattern_to_regex(pattern))

    def matches(self, module_path: str) -> bool:
        return bool(self._regex.match(module_path))


def compile_watchlist(patterns: list[str] | tuple[str, ...]) -> list[WatchPath]:
    return [WatchPath.parse(p) for p in patterns]


def matching_paths(
    named_modules: list[tuple[str, object]],
    watchlist: list[WatchPath],
) -> list[tuple[str, object]]:
    """Return the subset of ``named_modules`` matched by at least one pattern.

    Skips the root module (path ``""``) which is never a useful hook target.
    Deduplicates by path so the same module is not hooked twice.
    """
    out: list[tuple[str, object]] = []
    seen: set[str] = set()
    for path, mod in named_modules:
        if path == "" or path in seen:
            continue
        if any(w.matches(path) for w in watchlist):
            out.append((path, mod))
            seen.add(path)
    return out
