"""NDJsonSink — append one Snapshot per line to a file.

Optionally gzips on ``close()``. Designed for offline capture, not low-latency
streaming (the file is flushed after each write but not gzipped on the hot
path).
"""

from __future__ import annotations

import gzip
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..core.snapshot import Snapshot


class NDJsonSink:
    """Line-delimited JSON sink.

    Args:
        path: target file. Parent directories are created on first write.
        gzip_on_close: if True, after ``close()`` the file is gzipped in place
            (``run.ndjson`` → ``run.ndjson.gz``) and the original removed.
    """

    def __init__(self, path: str | Path, *, gzip_on_close: bool = False) -> None:
        self.path = Path(path)
        self.gzip_on_close = gzip_on_close
        self._fh: Any | None = None

    def _open(self) -> Any:
        if self._fh is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.path.open("a", encoding="utf-8")
        return self._fh

    async def write(self, snapshot: Snapshot) -> None:
        fh = self._open()
        fh.write(snapshot.to_json_line())
        fh.write("\n")
        fh.flush()

    async def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        if self.gzip_on_close and self.path.exists():
            gz_path = self.path.with_suffix(self.path.suffix + ".gz")
            with self.path.open("rb") as src, gzip.open(gz_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            self.path.unlink()
