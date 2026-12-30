"""Shared fetching logic for the TranscriptFetch document loaders.

Both the LangChain loader and the LlamaIndex reader vendor this module
unchanged: it turns "these videos / this channel / this playlist / this
search" into a stream of :class:`Record` (one per video, or one per chunk),
and the framework wrapper only maps a record onto its own ``Document`` type.

Transcripts are fetched with the batch endpoint, 50 at a time. Videos without
captions are transcribed from their audio when ``mode`` allows it; the API
answers those with a job, which is polled here until it finishes, so the
caller always gets text or a logged skip, never a half-done item.

With ``use_channel_job`` a channel is loaded as one channel job (beta) instead:
start it, wait for it to end, then read every result.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from itertools import islice
from typing import Any, Literal

from transcriptfetch import TranscriptFetch
from transcriptfetch.errors import APIConnectionError, APIError, TranscriptFetchError

logger = logging.getLogger(__name__)

Mode = Literal["auto", "captions"]
BATCH_SIZE = 50
PAGE_SIZE = 50
CHANNEL_TABS = ("videos", "shorts", "live")


@dataclass
class Record:
    """One unit of text plus the metadata a framework Document carries."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = ""


@dataclass
class FetchOptions:
    videos: Sequence[str] = ()
    channel: str | None = None
    playlist: str | None = None
    search: str | None = None
    search_platform: str | None = None
    max_videos: int = 25
    mode: Mode = "auto"
    chunks: bool = False
    chunk_tokens: int = 500
    chunk_overlap: int = 50
    wait_for_audio: bool = True
    audio_timeout: float = 900.0
    poll_interval: float = 5.0
    continue_on_failure: bool = True
    language: str | None = None
    tab: str | None = None
    sort: str | None = None
    since_video_id: str | None = None
    query: str | None = None
    captions: bool | None = None
    duration: str | None = None
    upload_date: str | None = None
    use_channel_job: bool = False
    job_timeout: float = 3600.0


def normalize_videos(videos: str | Iterable[str] | None) -> list[str]:
    if videos is None:
        return []
    if isinstance(videos, str):
        return [videos]
    return [v for v in videos if v]


def validate(opts: FetchOptions) -> None:
    sources = sum(bool(x) for x in (opts.videos, opts.channel, opts.playlist, opts.search))
    if sources != 1:
        raise ValueError("Pass exactly one of: videos, channel, playlist, search.")
    if opts.mode not in ("auto", "captions"):
        raise ValueError('mode must be "auto" or "captions".')
    if opts.max_videos < 1:
        raise ValueError("max_videos must be at least 1.")
    if opts.chunks and not 100 <= opts.chunk_tokens <= 2000:
        raise ValueError("chunk_tokens must be between 100 and 2000.")
    if opts.chunks and not 0 <= opts.chunk_overlap < min(opts.chunk_tokens, 201):
        raise ValueError("chunk_overlap must be 0 to 200 and smaller than chunk_tokens.")
    # An option that the chosen source cannot use would be silently ignored.
    if not opts.channel:
        for name in ("tab", "since_video_id", "query"):
            if getattr(opts, name) is not None:
                raise ValueError(f"{name} only applies to channel.")
        if opts.use_channel_job:
            raise ValueError("use_channel_job only applies to channel.")
    if not opts.search:
        for name in ("captions", "duration", "upload_date"):
            if getattr(opts, name) is not None:
                raise ValueError(f"{name} only applies to search.")
    if opts.sort is not None and not (opts.channel or opts.search):
        raise ValueError("sort only applies to channel and search.")
    if opts.tab is not None and opts.tab not in CHANNEL_TABS:
        raise ValueError('tab must be "videos", "shorts" or "live".')
    if opts.use_channel_job and opts.query is not None:
        raise ValueError("A channel job cannot take query.")
    if opts.language and opts.search and opts.search_platform == "instagram":
        raise ValueError("language works with YouTube and TikTok only.")


def _targets(client: TranscriptFetch, opts: FetchOptions) -> list[str]:
    """The video URLs (or IDs) to fetch, capped at max_videos for listings."""
    if opts.videos:
        return list(opts.videos)
    tr = client.transcripts
    page = min(PAGE_SIZE, opts.max_videos)
    if opts.channel:
        rows = tr.iter_channel(
            opts.channel,
            limit=page,
            tab=opts.tab,
            sort=opts.sort,
            query=opts.query,
            since_video_id=opts.since_video_id,
        )
    elif opts.playlist:
        rows = tr.iter_playlist(opts.playlist, limit=page)
    else:
        rows = tr.iter_search(
            opts.search or "",
            platform=opts.search_platform,
            limit=page,
            upload_date=opts.upload_date,
            duration=opts.duration,
            sort=opts.sort,
            captions=opts.captions,
        )
    return [row.url or row.video_id for row in islice(rows, opts.max_videos)]


def _chunk_sizes(opts: FetchOptions) -> Any:
    if not opts.chunks:
        return None
    return {"max_tokens": opts.chunk_tokens, "overlap_tokens": opts.chunk_overlap}


def _platform(url: str) -> str | None:
    """Batch results carry no platform field, so read it off the URL."""
    host = url.split("://", 1)[-1].split("/", 1)[0].lower()
    for needle, name in (("youtu", "youtube"), ("tiktok", "tiktok"), ("instagram", "instagram")):
        if needle in host:
            return name
    return None


def _base_metadata(item: Any, requested: str) -> dict[str, Any]:
    url = item.url or requested
    meta = {
        "source": url,
        "video_id": item.video_id or None,
        "platform": getattr(item, "platform", None) or _platform(url),
        "title": item.title,
        "channel": item.channel,
        "duration": item.duration,
        "language": item.language,
        "transcript_source": item.source,
    }
    return {k: v for k, v in meta.items() if v is not None}


def _records(item: Any, requested: str, chunked: bool) -> Iterator[Record]:
    meta = _base_metadata(item, requested)
    vid = meta.get("video_id") or requested
    chunks = getattr(item, "chunks", None) or []
    if chunked and chunks:
        video_url = meta.get("source")
        for c in chunks:
            m = dict(meta)
            m.update({"video_url": video_url, "chunk_index": c.index, "tokens": c.tokens})
            if c.start is not None:
                m["start"] = c.start
            if c.end is not None:
                m["end"] = c.end
            if c.url:
                m["source"] = c.url  # a link to the moment this chunk starts
            yield Record(text=c.text, metadata=m, id=f"{vid}:{c.index}")
        return
    if item.text:
        yield Record(text=item.text, metadata=meta, id=str(vid))


def _fail(opts: FetchOptions, video: str, why: str) -> None:
    if not opts.continue_on_failure:
        raise TranscriptFetchError(f"{video}: {why}")
    logger.warning("TranscriptFetch: skipped %s (%s)", video, why)


def _await_job(client: TranscriptFetch, opts: FetchOptions, video: str, job_id: str) -> Any:
    """Poll an audio-transcription job until it finishes or times out."""
    deadline = time.monotonic() + opts.audio_timeout
    while True:
        t = client.transcripts.job(job_id)
        if t.status != "processing":
            return t
        if time.monotonic() >= deadline:
            _fail(opts, video, f"audio transcription still running after {opts.audio_timeout:.0f}s")
            return None
        time.sleep(opts.poll_interval)


def _start_channel_job(client: TranscriptFetch, opts: FetchOptions) -> str:
    # Without waiting for audio, a captionless video is skipped, so do not pay for it.
    transcripts: dict[str, Any] = {
        "mode": opts.mode if opts.wait_for_audio else "captions",
        "timestamps": False,  # Documents hold text; chunks keep their times.
    }
    if opts.language:
        transcripts["language"] = opts.language
    if opts.chunks:
        transcripts["chunks"] = _chunk_sizes(opts)
    job = client.channel_jobs.create(
        opts.channel or "",
        tab=opts.tab,
        sort=opts.sort,
        since_video_id=opts.since_video_id,
        max_videos=opts.max_videos,
        transcripts=transcripts,
    )
    return job.id


def _cancel_channel_job(client: TranscriptFetch, job_id: str) -> None:
    try:
        client.channel_jobs.cancel(job_id)
    except TranscriptFetchError as e:
        logger.warning("TranscriptFetch: could not cancel channel job %s (%s)", job_id, e)


def _await_channel_job(client: TranscriptFetch, opts: FetchOptions, job_id: str) -> Any:
    """The job once it ends, or None if it is still running after ``job_timeout``."""
    deadline = time.monotonic() + opts.job_timeout
    while True:
        try:
            return client.channel_jobs.wait(
                job_id,
                timeout=max(0.0, deadline - time.monotonic()),
                poll_interval=opts.poll_interval,
            )
        except (APIConnectionError, APIError) as e:
            # A passing failure to read the job says nothing about the job. The
            # SDK also raises a timeout error when the time to wait is up.
            if isinstance(e, APIError) and e.status != 429 and e.status < 500:
                raise
            if time.monotonic() >= deadline:
                return None
        time.sleep(opts.poll_interval)


def _channel_job_records(client: TranscriptFetch, opts: FetchOptions) -> Iterator[Record]:
    job_id = _start_channel_job(client, opts)
    logger.info("TranscriptFetch: started channel job %s", job_id)
    try:
        job = _await_channel_job(client, opts, job_id)
    except KeyboardInterrupt:
        _cancel_channel_job(client, job_id)
        raise

    # Why the job did not complete, if it did not.
    why = None
    if job is None:
        _cancel_channel_job(client, job_id)
        why = f"still running after {opts.job_timeout:.0f}s, cancelled"
    elif job.status != "completed":
        err = job.error
        why = f"{err.code}: {err.message}" if err else job.status
    if why:
        if not opts.continue_on_failure:
            raise TranscriptFetchError(f"channel job {job_id}: {why}")
        logger.warning(
            "TranscriptFetch: channel job %s is incomplete (%s); loading what it finished",
            job_id,
            why,
        )

    loaded = False
    for row in client.channel_jobs.results(job_id, limit=PAGE_SIZE):
        # Name the video as the default path does: by the URL the listing gave,
        # which is what that path sends to batch and gets back as video_id.
        video = row.url or row.video_id
        if row.outcome == "ok" and not row.expired:
            for record in _records(row.model_copy(update={"video_id": video}), video, opts.chunks):
                loaded = True
                yield record
        elif row.outcome in ("ok", "error"):
            err = row.error
            _fail(opts, video, f"{err.code}: {err.message}" if err else "no transcript")
        # "pending" and "processing" are left over from a job that stopped early.
    # A job that failed with nothing to show raises, as a failed channel listing does.
    if job is not None and why and not loaded:
        raise TranscriptFetchError(f"channel job {job_id}: {why}")


def iter_records(client: TranscriptFetch, opts: FetchOptions) -> Iterator[Record]:
    validate(opts)
    if opts.use_channel_job:
        yield from _channel_job_records(client, opts)
        return
    targets = _targets(client, opts)
    pending: list[tuple] = []  # (video, job_id) for audio jobs
    for start in range(0, len(targets), BATCH_SIZE):
        group = targets[start : start + BATCH_SIZE]
        try:
            resp = client.transcripts.batch(
                group, mode=opts.mode, language=opts.language, chunks=_chunk_sizes(opts)
            )
        except TranscriptFetchError as e:
            if not opts.continue_on_failure:
                raise
            for video in group:
                _fail(opts, video, str(e))
            continue
        for video, result in zip(group, resp.results):
            if result.outcome == "ok":
                yield from _records(result, video, opts.chunks)
            elif result.outcome == "processing" and result.job_id:
                if opts.wait_for_audio:
                    pending.append((video, result.job_id))
                else:
                    _fail(opts, video, "needs audio transcription (wait_for_audio=False)")
            else:
                err = result.error
                _fail(opts, video, f"{err.code}: {err.message}" if err else "no transcript")
    for video, job_id in pending:
        try:
            t = _await_job(client, opts, video, job_id)
        except TranscriptFetchError as e:
            _fail(opts, video, str(e))
            continue
        if t is not None and t.text:
            yield from _records(t, video, opts.chunks)
        elif t is not None:
            _fail(opts, video, "audio transcription returned no text")
