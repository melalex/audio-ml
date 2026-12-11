"""Read single members of a remote zip archive without downloading all of it.

`HttpRangeFile` is a read-only, seekable file over HTTP Range requests with a small
block cache. `zipfile.ZipFile` only needs `seek`/`tell`/`read`, so it can list a remote
archive (end-of-central-directory, then central directory) and extract one member
with a handful of requests. TAU-NIGENS' 1.9 GB eval archives are read this way, one
60 s clip (~23 MB) at a time.
"""

from __future__ import annotations

import io
import logging
import re
import shutil
import time
import urllib.request
import zipfile
from collections import OrderedDict
from pathlib import Path

log = logging.getLogger(__name__)

BLOCK_BYTES = 1 << 20
CACHED_BLOCKS = 32
ATTEMPTS = 5
RETRY_DELAY_S = 5.0


class HttpRangeFile(io.RawIOBase):
    """A remote file read with `Range: bytes=a-b` requests, `block_bytes` at a time."""

    def __init__(self, url: str, block_bytes: int = BLOCK_BYTES) -> None:
        super().__init__()
        self.url = url
        self.block_bytes = block_bytes
        self._pos = 0
        self._blocks: OrderedDict[int, bytes] = OrderedDict()
        self.size = self._probe_size()

    def _request(self, start: int, end: int) -> tuple[bytes, str | None]:
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={start}-{end}"}
        )
        for attempt in range(1, ATTEMPTS + 1):
            try:
                with urllib.request.urlopen(request, timeout=60) as resp:
                    if resp.status != 206:
                        raise OSError(
                            f"{self.url}: no Range support (HTTP {resp.status})"
                        )
                    return resp.read(), resp.headers.get("Content-Range")
            except OSError as err:
                if attempt == ATTEMPTS:
                    raise
                log.warning("%s: %s (attempt %d)", self.url, err, attempt)
                time.sleep(RETRY_DELAY_S)
        raise AssertionError("unreachable")

    def _probe_size(self) -> int:
        _, content_range = self._request(0, 0)
        match = re.fullmatch(r"bytes 0-0/(\d+)", content_range or "")
        if not match:
            raise OSError(f"{self.url}: unexpected Content-Range {content_range!r}")
        return int(match.group(1))

    def _block(self, index: int) -> bytes:
        if index in self._blocks:
            self._blocks.move_to_end(index)
            return self._blocks[index]
        start = index * self.block_bytes
        end = min(start + self.block_bytes, self.size) - 1
        data, _ = self._request(start, end)
        if len(data) != end - start + 1:
            raise OSError(f"{self.url}: short block {start}-{end}: {len(data)} bytes")
        self._blocks[index] = data
        if len(self._blocks) > CACHED_BLOCKS:
            self._blocks.popitem(last=False)
        return data

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self.size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def readinto(self, buffer) -> int:  # type: ignore[override]
        view = memoryview(buffer).cast("B")
        n = min(len(view), max(0, self.size - self._pos))
        done = 0
        while done < n:
            index, offset = divmod(self._pos + done, self.block_bytes)
            block = self._block(index)
            take = min(n - done, len(block) - offset)
            view[done : done + take] = block[offset : offset + take]
            done += take
        self._pos += n
        return n


def remote_zip(url: str) -> zipfile.ZipFile:
    """The zip archive at `url`, read lazily over HTTP Range requests."""
    return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url), BLOCK_BYTES))


def extract_member(archive: zipfile.ZipFile, member: str, dest: Path) -> Path:
    """Write `member` of `archive` to `dest` (via `<dest>.part`)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with archive.open(member) as src, part.open("wb") as out:
        shutil.copyfileobj(src, out, BLOCK_BYTES)
    part.rename(dest)
    return dest
