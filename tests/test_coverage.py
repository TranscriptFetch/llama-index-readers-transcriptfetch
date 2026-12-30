"""Keeps api-coverage.json honest: every operation it lists is called through
the reader against a fake API, and the fields sent must be exactly those listed."""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import respx

from llama_index.readers.transcriptfetch import TranscriptFetchReader

BASE = "https://api.test"
COVERS = json.loads((Path(__file__).parent.parent / "api-coverage.json").read_text())["covers"]
# The SDK sends the batch list under its older key, which the API also accepts.
ALIASES = {"videoIds": "video_ids"}


def _ok(data: dict) -> httpx.Response:
    return httpx.Response(200, json={"ok": True, "data": data})


def _answer(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    body = json.loads(request.content) if request.content else {}
    if path.endswith("/transcripts/batch"):
        return _ok({"results": [{"video_id": "a", "outcome": "processing", "job_id": "j1"}]})
    if "/transcripts/jobs/" in path:
        return _ok({"video_id": "a", "text": "words"})
    if path.startswith("/api/v2/jobs/channel"):
        if request.method == "POST":
            return _ok({"id": "cjob_1", "status": "queued"})
        if request.url.params.get("limit") == "1":
            return _ok({"id": "cjob_1", "status": "running"})
        more = None if request.url.params.get("cursor") else "25"
        return _ok({"id": "cjob_1", "results": [], "next_cursor": more})
    more = None if body.get("cursor") else "next"
    return _ok({"videos": [{"videoId": "a"}], "next_cursor": more})


def _operation(request: httpx.Request) -> str:
    path = request.url.path
    path = re.sub(r"(/transcripts/jobs/)[^/]+$", r"\1{jobId}", path)
    path = re.sub(r"(/jobs/channel/)[^/]+$", r"\1{channelJobId}", path)
    return f"{request.method} {path}"


@respx.mock
def test_coverage_file_matches_what_is_sent() -> None:
    respx.route().mock(side_effect=_answer)
    reader = TranscriptFetchReader(api_key="k", base_url=BASE, chunks=True, language="es")
    reader.load_data(channel="@c", tab="shorts", sort="popular", query="q",
                     since_video_id="v", max_videos=2)
    reader.load_data(playlist="PL1", max_videos=2)
    reader.load_data(search="q", search_platform="youtube", captions=True, duration="long",
                     upload_date="week", sort="views", max_videos=2)
    job_reader = TranscriptFetchReader(
        api_key="k", base_url=BASE, chunks=True, language="es",
        use_channel_job=True, job_timeout=0,
    )
    job_reader.load_data(channel="@c", tab="live", sort="newest", since_video_id="v")

    sent: dict[str, set[str]] = {}
    for call in respx.calls:
        request = call.request
        fields = json.loads(request.content) if request.content else {}
        names = set(fields) | set(request.url.params.keys())
        sent.setdefault(_operation(request), set()).update(ALIASES.get(n, n) for n in names)
    assert sent == {op: set(fields) for op, fields in COVERS.items()}
