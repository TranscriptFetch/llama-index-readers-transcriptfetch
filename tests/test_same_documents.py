"""A video is the same Document either way, so switching stores nothing twice."""

from __future__ import annotations

import httpx
import pytest
import respx

from llama_index.readers.transcriptfetch import TranscriptFetchReader

BASE = "https://api.test"
URL = "https://www.youtube.com/watch?v=aircAruvnKk"
# What batch and a channel job each say about one video: batch echoes the string
# it was sent as video_id, a job gives the bare ID and the listed URL.
TRANSCRIPT = {
    "outcome": "ok", "url": URL, "title": "T", "channel": "C", "duration": 60, "language": "en",
    "source": "captions", "text": "words",
    "chunks": [{"index": 0, "text": "words", "start": 1.0, "end": 2.0, "tokens": 1,
                "url": URL + "&t=1s"}],
}


def _ok(data: dict) -> httpx.Response:
    return httpx.Response(200, json={"ok": True, "data": data})


@pytest.mark.parametrize("chunks", [False, True])
@respx.mock
def test_same_id_and_metadata_with_and_without_a_channel_job(chunks: bool) -> None:
    respx.post(f"{BASE}/api/v2/transcripts/channel").mock(
        return_value=_ok({"videos": [{"videoId": "aircAruvnKk", "url": URL}]})
    )
    respx.post(f"{BASE}/api/v2/transcripts/batch").mock(
        return_value=_ok({"results": [{**TRANSCRIPT, "video_id": URL}]})
    )
    respx.post(f"{BASE}/api/v2/jobs/channel").mock(return_value=_ok({"id": "cjob_1"}))
    respx.get(f"{BASE}/api/v2/jobs/channel/cjob_1").mock(
        return_value=_ok({
            "id": "cjob_1", "status": "completed", "platform": "youtube",
            "results": [{**TRANSCRIPT, "video_id": "aircAruvnKk"}],
        })
    )
    default, job = (
        TranscriptFetchReader(
            chunks=chunks, use_channel_job=use, api_key="k", base_url=BASE
        ).load_data(channel="@x")
        for use in (False, True)
    )
    # The id 0.1.1 gave a video loaded from a channel.
    assert default[0].id_ == (f"{URL}:0" if chunks else URL)
    assert [(d.id_, d.text, d.metadata) for d in job] == [
        (d.id_, d.text, d.metadata) for d in default
    ]
