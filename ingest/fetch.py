"""One streaming pass over a source of one page per line, keeping gold pages and sampling the rest.

The source is checked against its pinned response headers before any of it is read, and is never
held on disk or in memory whole: only kept pages are held, until the pass ends. A connection that
drops resumes from the byte it reached with a Range request, checked against the same pins.

Every page whose id is in the gold set is kept. The other pages compete for the places the gold
pages leave under the cap: a reservoir holds the ones with the smallest sha256 of seed and page id
seen so far, so the sample depends only on the seed and the page ids. The kept pages are written
verbatim in source order, with a manifest of the gold and distractor counts and the subset's sha256.
"""

import hashlib
import heapq
import http.client
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Collection, Iterator, Mapping
from pathlib import Path
from typing import Any

SUBSET = "subset.jsonl"
MANIFEST = "manifest.json"
BLOCK = 1 << 20
RETRIES = 5
TIMEOUT = 60


def open_from(url: str, offset: int) -> http.client.HTTPResponse:
    """A response for `url` from byte `offset` to the end."""
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=TIMEOUT)


def fetch(
    url: str,
    pinned_headers: Mapping[str, str],
    page_id: Callable[[bytes], str],
    *,
    gold: Collection[str],
    cap: int,
    out: Path,
    seed: int = 0,
    opener: Callable[[str, int], Any] = open_from,
) -> dict[str, int | str]:
    """Keep every gold page and at most `cap` pages, write them to `out`; return the manifest."""
    gold = frozenset(gold)
    room = cap - len(gold)
    if room < 0:
        raise ValueError(f"{len(gold)} gold pages do not fit under the cap of {cap}")
    kept: list[tuple[int, bytes]] = []
    reservoir: list[tuple[int, int, bytes]] = []
    found = set()
    for position, line in enumerate(_lines(url, pinned_headers, opener)):
        page = page_id(line)
        if page in gold:
            found.add(page)
            kept.append((position, line))
        elif room:
            entry = (-_rank(seed, page), position, line)
            if len(reservoir) < room:
                heapq.heappush(reservoir, entry)
            else:
                heapq.heappushpop(reservoir, entry)
    if missing := gold - found:
        raise ValueError(f"{len(missing)} gold pages are not in the source, such as {min(missing)}")
    pages = sorted(kept + [(position, line) for _, position, line in reservoir])
    return _write(out, [line for _, line in pages], len(kept), len(reservoir))


def _rank(seed: int, page: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{page}".encode()).digest(), "big")


def _lines(
    url: str, pinned_headers: Mapping[str, str], opener: Callable[[str, int], Any]
) -> Iterator[bytes]:
    """Each line of the source without its newline, read once from start to end."""
    total = int(pinned_headers["Content-Length"])
    offset, rest, stalls = 0, b"", 0
    while offset < total:
        if stalls > RETRIES:
            raise ConnectionError(f"{url} stopped at byte {offset} after {RETRIES} retries")
        time.sleep(2**stalls - 1)
        reached = offset
        try:
            with opener(url, offset) as response:
                _verify(url, response, pinned_headers, offset, total)
                while offset < total and (block := response.read(BLOCK)):
                    offset += len(block)
                    *lines, rest = (rest + block).split(b"\n")
                    yield from lines
        except urllib.error.HTTPError:
            raise
        except (OSError, http.client.HTTPException):
            pass
        stalls = 0 if offset > reached else stalls + 1
    if rest:
        yield rest


def _verify(
    url: str, response: Any, pinned_headers: Mapping[str, str], offset: int, total: int
) -> None:
    """Refuse `response` unless it is the pinned source from byte `offset`."""
    if offset:
        status = 206
        expected = {k: v for k, v in pinned_headers.items() if k.lower() != "content-length"}
        expected["Content-Range"] = f"bytes {offset}-{total - 1}/{total}"
    else:
        status, expected = 200, pinned_headers
    if response.status != status:
        raise RuntimeError(f"{url} answered {response.status} for byte {offset}, not {status}")
    for name, value in expected.items():
        if (got := response.headers.get(name)) != value:
            raise RuntimeError(f"{url} has {name} {got!r}, not the pinned {value!r}")


def _write(out: Path, lines: list[bytes], gold: int, distractors: int) -> dict[str, int | str]:
    data = b"".join(line + b"\n" for line in lines)
    out.mkdir(parents=True, exist_ok=True)
    part = out / f"{SUBSET}.part"
    part.write_bytes(data)
    part.replace(out / SUBSET)
    digest = hashlib.sha256(data).hexdigest()
    manifest = {"gold_pages": gold, "distractor_pages": distractors, "sha256": digest}
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
