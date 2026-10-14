"""Where KILT's files are fetched from, the pins that identify them, and how a page is identified.

The knowledge source at URL is one JSON page per line and too large to hash on every fetch, so it
is pinned by the response headers in PINNED_HEADERS: a response whose headers differ is a different
file. Each task file in TASKS is pinned by the sha256 of its bytes. Gold ids and cluster ids name a
page as ID_PREFIX followed by its page id.
"""

import json

URL = "https://dl.fbaipublicfiles.com/KILT/kilt_knowledgesource.json"
PINNED_HEADERS = {
    "Content-Length": "37318876722",
    "Last-Modified": "Mon, 01 Aug 2022 22:54:39 GMT",
    "ETag": '"02c88a8a69b9b7a799150f80192b345e-7"',
}
TASKS = {
    "hotpotqa": (
        "https://dl.fbaipublicfiles.com/KILT/hotpotqa-dev-kilt.jsonl",
        "7f2efbc22c462eb5710e5ecd99447702e7f48203eecd4489bf32a332389d70b6",
    ),
    "nq": (
        "https://dl.fbaipublicfiles.com/KILT/nq-dev-kilt.jsonl",
        "1bcdb150fb10504bd80b915730cde1b384c21647bcf14a4592e4e5df42cc6dfb",
    ),
}
ID_PREFIX = "enwiki:"


def page_id(line: bytes) -> str:
    """The id of the page on one raw line of the knowledge source."""
    return json.loads(line)["wikipedia_id"]
