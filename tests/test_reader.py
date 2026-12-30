from __future__ import annotations

import json

import httpx
import pytest
import respx
from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import MetadataMode
from transcriptfetch.errors import TranscriptFetchError

from llama_index.readers.transcriptfetch import TranscriptFetchReader

BASE = "https://api.test"
CHUNKS = [
    {"index": 0, "text": "first", "start": 0.0, "end": 30.5, "tokens": 400,
     "url": "https://www.youtube.com/watch?v=a&t=0s"},
    {"index": 1, "text": "second", "start": 28.0, "end": 61.0, "tokens": 380,
     "url": "https://www.youtube.com/watch?v=a&t=28s"},
]


def _batch(results: list) -> dict:
    return {"ok": True, "data": {"kind": "transcript_batch", "results": results}}


def _item(vid: str, **extra) -> dict:
    return {"video_id": vid, "outcome": "ok", "url": f"https://www.youtube.com/watch?v={vid}",
            "title": f"Video {vid}", "channel": "Example", "source": "captions",
            "text": f"text of {vid}", **extra}


def test_is_a_reader() -> None:
    assert BaseReader.__name__ in [c.__name__ for c in TranscriptFetchReader.__mro__]


@respx.mock
def test_load_per_video() -> None:
    respx.post(f"{BASE}/api/v2/transcripts/batch").mock(
        return_value=httpx.Response(200, json=_batch([_item("a"), _item("b")]))
    )
    docs = TranscriptFetchReader(api_key="k", base_url=BASE).load_data(["a", "b"])
    assert [d.text for d in docs] == ["text of a", "text of b"]
    assert docs[0].id_ == "a"
    assert docs[0].metadata["platform"] == "youtube"


@respx.mock
def test_chunks_keep_links_out_of_embeddings() -> None:
    route = respx.post(f"{BASE}/api/v2/transcripts/batch").mock(
        return_value=httpx.Response(200, json=_batch([_item("a", chunks=CHUNKS)]))
    )
    reader = TranscriptFetchReader(api_key="k", base_url=BASE, chunks=True, chunk_tokens=300)
    docs = reader.load_data("a")
    assert [d.text for d in docs] == ["first", "second"]
    d = docs[1]
    assert d.metadata["source"] == "https://www.youtube.com/watch?v=a&t=28s"
    assert d.id_ == "a:1"
    embedded = d.get_content(metadata_mode=MetadataMode.EMBED)
    assert "Video a" in embedded and "t=28s" not in embedded
    assert json.loads(route.calls.last.request.content)["chunks"] == {
        "max_tokens": 300, "overlap_tokens": 50,
    }


@respx.mock
def test_search_platform_is_sent() -> None:
    search = respx.post(f"{BASE}/api/v2/transcripts/search").mock(
        return_value=httpx.Response(200, json={"ok": True, "data": {"kind": "video_list", "videos": [
            {"videoId": "1", "url": "https://www.tiktok.com/@x/video/1"},
        ]}})
    )
    respx.post(f"{BASE}/api/v2/transcripts/batch").mock(
        return_value=httpx.Response(200, json=_batch([
            {**_item("1"), "url": "https://www.tiktok.com/@x/video/1"},
        ]))
    )
    docs = TranscriptFetchReader(api_key="k", base_url=BASE).load_data(
        search="sourdough", search_platform="tiktok", max_videos=1
    )
    assert json.loads(search.calls.last.request.content)["platform"] == "tiktok"
    assert docs[0].metadata["platform"] == "tiktok"


def test_one_source_only() -> None:
    with pytest.raises(ValueError):
        TranscriptFetchReader(api_key="k").load_data("a", channel="@b")


JOB_URL = f"{BASE}/api/v2/jobs/channel/cjob_1"


def _job(status: str = "completed", results: list | None = None, **extra) -> httpx.Response:
    data = {"kind": "channel_job", "id": "cjob_1", "status": status,
            "results": results or [], "next_cursor": None, **extra}
    return httpx.Response(200, json={"ok": True, "data": data})


def _start_job() -> respx.Route:
    return respx.post(f"{BASE}/api/v2/jobs/channel").mock(
        return_value=httpx.Response(202, json={"ok": True, "data": {"id": "cjob_1"}})
    )


def _job_reader(**kwargs) -> TranscriptFetchReader:
    return TranscriptFetchReader(api_key="k", base_url=BASE, use_channel_job=True, **kwargs)


@respx.mock
def test_plain_calls_send_nothing_new() -> None:
    listing = respx.post(f"{BASE}/api/v2/transcripts/channel").mock(
        return_value=httpx.Response(200, json={"ok": True, "data": {"videos": [{"videoId": "a"}]}})
    )
    batch = respx.post(f"{BASE}/api/v2/transcripts/batch").mock(
        return_value=httpx.Response(200, json=_batch([_item("a")]))
    )
    TranscriptFetchReader(api_key="k", base_url=BASE).load_data(channel="@c")
    assert json.loads(listing.calls.last.request.content) == {"channel": "@c", "limit": 25}
    assert json.loads(batch.calls.last.request.content) == {"video_ids": ["a"], "mode": "auto"}


@respx.mock
def test_channel_job_reads_every_page(monkeypatch) -> None:
    monkeypatch.setattr("time.sleep", lambda _: None)
    start = _start_job()
    respx.get(JOB_URL).mock(side_effect=[
        _job("running"),
        _job(),
        _job(results=[_item("a")], next_cursor="25"),
        _job(results=[_item("b"), {"video_id": "c", "outcome": "error",
                                   "error": {"code": "no_captions", "message": "none"}}]),
    ])
    cancel = respx.delete(JOB_URL)
    docs = _job_reader(mode="captions", language="es").load_data(channel="@c", max_videos=60)
    assert [d.id_ for d in docs] == [
        "https://www.youtube.com/watch?v=a", "https://www.youtube.com/watch?v=b",
    ]
    assert json.loads(start.calls.last.request.content) == {
        "channel": "@c", "max_videos": 60,
        "transcripts": {"mode": "captions", "timestamps": False, "language": "es"},
    }
    assert not cancel.called


@respx.mock
def test_channel_job_timeout_cancels_and_keeps_what_it_fetched() -> None:
    _start_job()
    respx.get(JOB_URL).mock(side_effect=[
        _job("running"),
        _job("cancelled", [_item("a"), {"video_id": "b", "outcome": "pending"}]),
    ])
    cancel = respx.delete(JOB_URL).mock(return_value=_job("cancelled"))
    docs = _job_reader(job_timeout=0).load_data(channel="@c")
    assert [d.text for d in docs] == ["text of a"]
    assert cancel.called


@respx.mock
def test_channel_job_timeout_raises_when_asked_to() -> None:
    _start_job()
    respx.get(JOB_URL).mock(return_value=_job("running"))
    cancel = respx.delete(JOB_URL).mock(return_value=_job("cancelled"))
    with pytest.raises(TranscriptFetchError, match="cjob_1"):
        _job_reader(job_timeout=0, continue_on_failure=False).load_data(channel="@c")
    assert cancel.called


@respx.mock
def test_failed_channel_job_with_nothing_raises() -> None:
    _start_job()
    respx.get(JOB_URL).mock(
        return_value=_job("failed", error={"code": "not_found", "message": "No such channel."})
    )
    with pytest.raises(TranscriptFetchError, match="not_found"):
        _job_reader().load_data(channel="@c")


@pytest.mark.parametrize("kwargs", [
    {"videos": "a", "tab": "shorts"},
    {"channel": "@c", "captions": True},
    {"channel": "@c", "tab": "playlists"},
    {"playlist": "PL1", "sort": "views"},
])
def test_options_must_fit_the_source(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        TranscriptFetchReader(api_key="k").load_data(**kwargs)
