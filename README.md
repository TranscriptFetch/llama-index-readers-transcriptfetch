# LlamaIndex Readers Integration: TranscriptFetch

Transcripts of YouTube, TikTok and Instagram videos as LlamaIndex Documents, from a single link to whole channels, playlists and searches, via [TranscriptFetch](https://transcriptfetch.com/?utm_source=github&utm_medium=integration&utm_campaign=llama-index-readers-transcriptfetch). With `chunks=True` the API splits each transcript into embedding-sized pieces with a link to the moment each one starts, so answers can cite the exact second.

```bash
pip install llama-index-readers-transcriptfetch
export TRANSCRIPTFETCH_API_KEY="tf_live_..."   # free key: https://transcriptfetch.com
```

## Usage

```python
from llama_index.readers.transcriptfetch import TranscriptFetchReader

reader = TranscriptFetchReader()
docs = reader.load_data(["https://www.youtube.com/watch?v=aircAruvnKk"])
```

A whole channel, chunked, into an index:

```python
from llama_index.core import VectorStoreIndex

reader = TranscriptFetchReader(chunks=True)
docs = reader.load_data(channel="@3blue1brown", max_videos=20)

index = VectorStoreIndex.from_documents(docs)
response = index.as_query_engine().query("What does a neuron hold?")
for node in response.source_nodes:
    print(node.metadata["source"])  # https://www.youtube.com/watch?v=...&t=4s
```

Each chunk Document carries `source` (a link to that moment), `video_url`, `chunk_index`, `start`, `end`, `tokens`, `title`, `channel` and `platform`. Links, IDs and timings are kept out of the embedded text.

## Language

`TranscriptFetchReader(language="es")` asks for the captions in that language, and `language="original"` for the spoken language only. It works on YouTube and TikTok, so leave other sources out of the same load. A video without that track is skipped and not charged.

## Search filters and channel options

```python
docs = reader.load_data(search="sourdough", captions=True, duration="long", upload_date="month", sort="views")
docs = reader.load_data(channel="@3blue1brown", sort="popular", max_videos=10)
docs = reader.load_data(channel="@3blue1brown", since_video_id="aircAruvnKk")  # only newer videos
```

On `search` (YouTube only): `captions`, `duration` (`"short"`, `"medium"`, `"long"`), `upload_date` (`"hour"` to `"year"`) and `sort` (`"relevance"`, `"views"`). On `channel`: `since_video_id`, and on YouTube also `tab` (`"videos"`, `"shorts"`, `"live"`), `sort` (`"newest"`, `"popular"`, `"oldest"`) and `query` (search inside the channel, with `tab` and `sort` left unset).

## Large channels: channel jobs (beta)

```python
reader = TranscriptFetchReader(chunks=True, use_channel_job=True, job_timeout=7200)
docs = reader.load_data(channel="@3blue1brown", max_videos=500)
```

Instead of listing and fetching from your machine, the reader starts one [channel job](https://transcriptfetch.com/docs/channel-jobs?utm_source=github&utm_medium=integration&utm_campaign=llama-index-readers-transcriptfetch), waits for it to end and reads every result, so no Documents arrive before then. It is off by default.

- `max_videos` still caps the load (default 25). A job takes up to 1,000 videos on Free, Basic and Pro (one job at a time), and 25,000 on Mega and Scale (two).
- It costs what the default way costs: 1 credit per listing page and 1 per caption transcript. With `mode="auto"` (the default) a channel job can use AI transcription credits, as loading does today: 1 per started 5 minutes of audio for a video without captions. `mode="captions"` never does, and neither does `wait_for_audio=False`.
- `job_timeout` is in seconds (default 3600). A job still running then is cancelled, and what it finished is loaded with a warning. With `continue_on_failure=False` it raises instead.
- A job that fails also loads what it finished; one that failed with nothing raises.
- A video gets the same Document `id` and metadata as when the channel is loaded the default way.
- `query` cannot be used with a channel job.

## Sources

`load_data()` takes exactly one: `videos` (a URL or ID, or a list: YouTube, TikTok, Instagram, or a direct audio or video file URL), `channel` (a YouTube `@handle`, URL or ID, or a TikTok or Instagram profile URL), `playlist`, or `search` (YouTube unless `search_platform="tiktok"` or `"instagram"`). Listings are capped at `max_videos` (default 25). `lazy_load_data()` streams instead.

## Options

Set on the reader: `mode` (`"auto"` transcribes the audio of videos without captions; `"captions"` skips them and costs nothing), `chunks`, `chunk_tokens` (100 to 2000, default 500), `chunk_overlap` (0 to 200, default 50), `language`, `use_channel_job`, `job_timeout`, `wait_for_audio`, `audio_timeout`, `continue_on_failure`, `api_key`, `base_url`.

## Billing

A transcript or a listing page costs 1 credit, audio transcription 1 credit per started 5 minutes of audio, and failed requests are free. Every new account gets 50 free credits, no card needed.

## More

The API behind the reader: [YouTube transcript API](https://transcriptfetch.com/youtube-transcript-api?utm_source=github&utm_medium=integration&utm_campaign=llama-index-readers-transcriptfetch), [TikTok transcript API](https://transcriptfetch.com/tiktok-transcript-api?utm_source=github&utm_medium=integration&utm_campaign=llama-index-readers-transcriptfetch) and [Instagram transcript API](https://transcriptfetch.com/instagram-transcript-api?utm_source=github&utm_medium=integration&utm_campaign=llama-index-readers-transcriptfetch).
