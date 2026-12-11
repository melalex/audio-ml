"""Resumable HTTP downloads of public dataset archives.

`fetch()` streams one GET into `<dest>.part`. After a dropped or failed pass it resumes
with a Range request, and only renames the file to `dest` once it is complete
(adapted from algo-sandbox's `algo_sandbox.data.download`). `md5()` checks
the result against the checksum the dataset publishes.
"""

from __future__ import annotations

import hashlib
import logging
import time
import urllib.request
from pathlib import Path

from tqdm.auto import tqdm

log = logging.getLogger(__name__)

FETCH_ATTEMPTS = 10
FETCH_RETRY_DELAY_S = 10.0
CHUNK_BYTES = 1 << 20


def _fetch_once(url: str, part: Path) -> bool:
    """One pass of `url` into `part`, resuming it with a Range request when it already
    holds bytes. True when `part` is complete (the server's full length)."""
    have = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url)
    if have:
        request.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(request, timeout=120) as resp:
        if resp.status != 206:  # no resume support (or nothing to resume): restart
            have = 0
        length = resp.headers.get("Content-Length")
        total = have + int(length) if length else 0
        with (
            part.open("ab" if have else "wb") as out,
            tqdm(
                total=total, initial=have, unit="B", unit_scale=True, desc=part.name
            ) as bar,
        ):
            while chunk := resp.read(CHUNK_BYTES):
                out.write(chunk)
                bar.update(len(chunk))
    size = part.stat().st_size
    return size == total if total else size > 0


def fetch(url: str, dest: Path, md5sum: str | None = None) -> Path:
    """Download `url` to `dest` (via `<dest>.part`, renamed only once complete),
    resuming a short or failed pass up to `FETCH_ATTEMPTS` times. Checks `md5sum`
    when given (a mismatch deletes the file and raises)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, FETCH_ATTEMPTS + 1):
        try:
            if _fetch_once(url, part):
                break
            log.warning("%s: connection dropped early (attempt %d)", url, attempt)
        except OSError as err:  # URLError/HTTPError/connection resets
            log.warning("%s: %s (attempt %d)", url, err, attempt)
        if attempt < FETCH_ATTEMPTS:
            time.sleep(FETCH_RETRY_DELAY_S)
    else:
        raise OSError(
            f"{url}: incomplete after {FETCH_ATTEMPTS} attempts ({part} kept)"
        )
    if md5sum is not None and (got := md5(part)) != md5sum:
        part.unlink()
        raise OSError(f"{url}: md5 {got} != expected {md5sum}")
    part.rename(dest)
    return dest


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()
