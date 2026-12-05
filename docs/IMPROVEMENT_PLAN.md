# SYNCRA Improvement Plan

Review date: 2026-11-26, last updated 2026-12-04. Scope: everything under `app/`, `frontend/src/`, `tests/`, and the tooling config.

**Status on 2026-12-05.** All ten critical findings (C1–C10) are fixed, and so are the Phase 0 quick wins, the dead-code cleanup, the frontend fixes that need no new backend, and the open network binding (S1). What is still open:

- **Backend foundations (3.1–3.5):** the job queue with progress events, model unloading, a retention policy for renders, Alembic migrations, the `/config`, `/storage` and segment `PATCH` endpoints, pagination, response models, upload probing, parallel or cached dub synthesis, and the translation features in 3.3.
- **Frontend (section 4):** splitting the two large pages and the CSS, one catalog source, TanStack Query, an editable transcript, real job progress, a real waveform and timeline, the Studio items in 4.4, per-panel errors, and the accessibility items in 4.5.
- **Delivery (section 5):** CI, a Dockerfile for the app, frontend tests, pinned versions, a license, and a full README tree update.

Section 8 logs each fix with its verification.

## 1. What the app is

SYNCRA is a local-first AI media studio. It runs a FastAPI backend and a React + Vite frontend. Its job is to:

1. Transcribe audio and video with Whisper (and a model labeled "Parakeet TDT").
2. Translate transcripts with NLLB-200 (CTranslate2, int8, CPU) and keep each segment's timing.
3. Synthesize speech on the device with Supertonic 3.
4. Produce deliverables: SRT/VTT files, soft or burned-in subtitled video, dubbed video, and dubbed + subtitled video.

The UI has five routed screens: Dashboard, Live Editor, Dubbing Studio, Archive, and AI Status.

---

## 2. Critical findings (fix first)

These are correctness bugs or places where the app claims something it does not do.

| # | Finding | Where | Impact |
|---|---------|-------|--------|
| C1 | **Fixed 2026-11-30 with option B, the real Parakeet (see section 8).** "Parakeet TDT" is really Whisper `small`. The service loads `whisper.load_model("small")` and labels the result `parakeet`. | [parakeet_service.py](../app/services/parakeet_service.py) | README, UI, and `/health` all claim a model that is never used. `optimum`, `onnx` and `onnxruntime` are installed for nothing. |
| C2 | **Fixed 2026-11-26 (see section 8).** Heavy inference runs inside `async def` routes. Whisper, NLLB, Supertonic and FFmpeg all block the event loop. | [routers/transcription.py](../app/routers/transcription.py), [routers/tts.py](../app/routers/tts.py) | While one job runs, the whole server freezes. That includes `/health` and the Archive. |
| C3 | **Fixed 2026-11-26, completed 2026-11-30 with regression tests and legacy-data repair (see section 8).** Translated dub audio is written into `uploads/tts/`. On startup, `load_tts_cache` "recovers" every WAV there as a TTS history entry. | `translation_service.py`, `tts_service.py` (before the change) | Phantom "Recovered TTS audio" rows appear in Archive and Dashboard. |
| C4 | **Fixed 2026-11-30 (see section 8).** Deleting a TTS result leaves the audio file on disk. No endpoint serves a saved TTS file, and the cache entry does not store the file path. | [routers/tts.py](../app/routers/tts.py) | Disk leaks. Archive cannot replay TTS results. |
| C5 | **Fixed 2026-11-30 (see section 8).** TTS auto-detect never runs. `process_tts` turns an empty language into `"en"` before `synthesize_audio` gets a chance to detect it. | [tts_service.py](../app/services/tts_service.py) | Korean or Japanese text with no language set is spoken with English rules. |
| C6 | **Fixed 2026-12-04 (see section 8).** Standalone text-to-speech has no reachable screen. `TTSPage` is not routed, and `/tts` redirects to the editor, which only speaks transcript text. | [App.tsx](../frontend/src/App.tsx) | A headline README feature is missing from the UI. |
| C7 | **Fixed 2026-11-30 (see section 8).** Production deep links break. FastAPI serves `index.html` only at `/`, so refreshing `/editor/<id>` or `/studio/<id>` returns 404. | [main.py](../app/main.py) | The built app fails on refresh or on shared links. |
| C8 | **Fixed 2026-11-30 (see section 8).** `/health` reports `settings.DEVICE`, which is always `"cpu"`, not the detected CUDA device. Its model list is hard-coded. It never checks for FFmpeg or installed backends. | [health.py](../app/health.py) | The AI Status page can show "healthy" while FFmpeg or Supertonic is missing. |
| C9 | **Fixed 2026-11-26 (see section 8).** Tests write to the real `uploads/transcriptions_index.json`. Index paths are computed at import time, so the `UPLOAD_DIR` monkeypatch comes too late. | [tests/conftest.py](../tests/conftest.py) | Running pytest can corrupt real archive data. |
| C10 | **Fixed 2026-11-30 (see section 8).** The dub fitter cuts off speech. Audio more than 2x longer than its slot is sliced with `audio[:target_ms]`, and words are lost without a warning. | [audio_fit.py](../app/services/audio_fit.py) | Dubs drop endings of sentences, often in translated tracks, which run longer. |

### 2.1 How to fix each critical bug

Suggested order: C9 → C2 → C3, C4, C5 (all in the TTS service) → C7, C8 → C10 → C1 → C6. The first two protect data and stop the server from freezing. None of these snippets have been run yet.

#### C9. Tests write to the real archive

**Status: done.** Implemented in [tests/conftest.py](../tests/conftest.py), with a broader version of the approach below. See section 8.

Add a test setup file that points uploads at a temporary folder before any `app` import. Environment variables take priority over `.env` in pydantic-settings.

```python
# tests/conftest.py
import os, sys, tempfile, types

os.environ["UPLOAD_DIR"] = tempfile.mkdtemp(prefix="syncra-tests-")
sys.modules.setdefault("torch", types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False)))
sys.modules.setdefault("whisper", types.SimpleNamespace())
```

Before the next test run, check `uploads/transcriptions_index.json` and remove any entry with id `tx1` left by earlier runs. Long term, move cache loading into a FastAPI `lifespan` handler (see 3.1).

#### C2. Inference blocks the event loop

**Status: done.** Implemented as described below, with two changes. A semaphore limits how many heavy jobs run at once, instead of a plain lock, and it is re-entrant per thread. A per-project lock prevents lost updates. See section 8.

Move slow work onto worker threads, and add one lock so parallel jobs don't overload the CPU.

- In [transcription_service.py](../app/services/transcription_service.py), keep the upload step async. Move everything after the upload into a plain function and await it on a thread:
  ```python
  from fastapi.concurrency import run_in_threadpool
  result = await run_in_threadpool(_extract_and_transcribe, file_path, is_video, model_type, language, model, task)
  ```
- In [tts_service.py](../app/services/tts_service.py), wrap `synthesize_audio` and `save_audio_to_file` in `process_tts` the same way.
- In [routers/transcription.py](../app/routers/transcription.py), change the translate, translate-TTS, subtitle, embed and dub routes from `async def` to `def`. FastAPI then runs them in its threadpool. `post_subtitle` calls `await get_subtitle(...)`, so drop that `await` too.
- Add a shared lock around every model call and FFmpeg render. Add a second lock inside both `persist_*_cache` functions so two threads can't write the JSON index at once.
  ```python
  INFERENCE_LOCK = threading.Lock()
  with INFERENCE_LOCK:
      result = whisper.transcribe(...)
  ```

#### C3. Phantom TTS history entries

**Status: done another way, completed 2026-11-30.** The move to Garage stores translated audio under `projects/<id>/audio/`, and the file-scanning recovery no longer exists. The migration script skips the existing phantom entries. It also repairs the 15 genuine TTS recordings that the old recovery had saved with no text and a duration of 0. Regression tests cover the bug. See section 8. The steps below described the fix for the old file layout.

1. In [config.py](../app/config.py), add a `translation_audio_dir` property that returns `uploads/translation_audio`, like the other folder properties.
2. Point `_translation_audio_path` in [translation_service.py](../app/services/translation_service.py) at that folder.
3. In `load_tts_cache`, skip any file or index entry whose id is not a UUID. Real TTS files are always named by UUID.
   ```python
   def _is_uuid(value: str) -> bool:
       try:
           uuid.UUID(value)
           return True
       except ValueError:
           return False
   ```

Existing translated audio keeps working, because the index stores each file's full path. The filter also clears the phantom rows already saved in `tts_index.json`.

#### C4. TTS files leak and can't be replayed

**Status: done.** Steps 1 and 3 shipped on 2026-11-26. Steps 2 and 4 shipped on 2026-11-30, together with the Archive Play button from C6 step 5. The audio route streams from storage with byte ranges instead of using `FileResponse` on a path. List and detail responses return `has_audio` instead of the storage key. See section 8.

1. Add `file_path: Optional[str] = None` and `output_format: str = "wav"` to `TTSCacheEntry` in [models/tts.py](../app/models/tts.py). Fill them in `process_tts` and in recovery.
2. Add a playback route to [routers/tts.py](../app/routers/tts.py):
   ```python
   @router.get("/result/{tts_id}/audio")
   def get_tts_audio(tts_id: str) -> FileResponse:
       entry = tts_cache.get(tts_id)
       if not entry or not entry.file_path or not Path(entry.file_path).is_file():
           raise HTTPException(404, "TTS audio not available")
       path = Path(entry.file_path)
       return FileResponse(path, media_type="audio/wav" if path.suffix == ".wav" else "audio/mpeg")
   ```
3. In the delete route, call `safe_remove_file(entry.file_path)` before removing the entry.
4. In `/tts/list`, use `model_dump(exclude={"file_path"})` so server paths are not sent to the browser.

#### C5. TTS auto-detect never runs

**Status: done.** Implemented with a shared `resolve_language()` instead of the inline condition below. "auto" also no longer maps to the unknown-language fallback, and detection now picks the dominant writing system. See section 8.

In `process_tts`, pass "no language" through instead of defaulting to English:

```python
lang = (language or "").strip().lower()
normalized_language = None if lang in {"", "auto"} else normalize_language_code(lang)
```

`synthesize_audio` already runs `detect_language` when it receives `None`. Store the detected language in the cache entry so history shows it.

#### C7. Production deep links return 404

**Status: done.** Implemented as below, with three additions. Missing files and `assets/` paths return 404 instead of `index.html`. `HEAD` requests are supported. `index.html` is sent with `Cache-Control: no-cache`. See section 8.

In [main.py](../app/main.py), replace the root route with a catch-all registered after the routers. It serves real files from `frontend/dist` and sends every other path to `index.html`.

```python
dist_root = frontend_dist.resolve()

@app.get("/{full_path:path}", include_in_schema=False)
async def spa(full_path: str):
    if full_path.startswith(("api/", "health", "docs", "redoc", "openapi.json")):
        raise HTTPException(404)
    candidate = (frontend_dist / full_path).resolve()
    if candidate.is_file() and candidate.is_relative_to(dist_root):
        return FileResponse(candidate)
    index = frontend_dist / "index.html"
    if index.exists():
        return FileResponse(index)
    return {"name": settings.APP_NAME, "docs": "/docs"}
```

The `is_relative_to` check blocks path traversal. This route also serves `vite.svg` and the `Logo` folder, so the separate Logo mount becomes optional.

#### C8. Health check reports the wrong device and checks nothing

**Status: done.** Implemented in a new [app/health.py](../app/health.py), together with the database and storage checks from the storage move. Each failed check also comes with a fix hint, and the AI Status page shows a Dependencies card. See section 8.

```python
from app.services.transcription_service import DEVICE, get_available_models as stt_models

checks = {
    "ffmpeg": shutil.which("ffmpeg") is not None,
    "whisper": importlib.util.find_spec("whisper") is not None,
    "supertonic": importlib.util.find_spec("supertonic") is not None,
    "ctranslate2": importlib.util.find_spec("ctranslate2") is not None,
}
status = "healthy" if all(checks.values()) else "degraded"
```

Return `DEVICE`, `checks` and `[m.id for m in stt_models()]`. Add `checks` to `HealthResponse` in the frontend types, and show a pass or fail row per check on the AI Status page.

#### C10. Dubs lose words

**Status: done.** Implemented as described in [app/services/audio_fit.py](../app/services/audio_fit.py), with two additions. Translated audio may let its last line run past the final subtitle, which pydub's overlay used to cut silently. The UI shows how many lines were sped up or cut short. See section 8.

Create one shared helper, such as `app/services/audio_fit.py`, and delete the two copies of `_fit_audio_to_duration` and `_audio_array_to_segment`. The helper:

1. Lets speech run into the silence before the next segment.
2. Speeds up with FFmpeg `atempo`, which keeps pitch and sounds better than pydub `speedup`.
3. If speech still doesn't fit, fades out and returns a warning instead of cutting silently.

```python
MAX_TEMPO = 1.5  # faster than this gets hard to follow

def time_stretch(audio: AudioSegment, rate: float) -> AudioSegment:
    buf = io.BytesIO()
    audio.export(buf, format="wav")
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", "pipe:0", "-filter:a", f"atempo={rate:.3f}", "-f", "wav", "pipe:1"],
        input=buf.getvalue(), capture_output=True, check=True,
    )
    return AudioSegment.from_file(io.BytesIO(out.stdout), format="wav")

def fit_speech(audio: AudioSegment, room_ms: int) -> tuple[AudioSegment, str | None]:
    if len(audio) <= room_ms:
        return audio, None
    audio = time_stretch(audio, min(len(audio) / room_ms, MAX_TEMPO))
    if len(audio) <= room_ms + 20:
        return audio, None
    over = len(audio) - room_ms
    return audio[:room_ms].fade_out(60), f"cut {over} ms"
```

Callers compute `room_ms` as the next segment's start minus this segment's start, and use the media end for the last segment. Collect warnings with segment ids. Save them as `fit_warnings` on the translation record and return a count in a response header, so the UI can show which lines need shorter text.

#### C1. "Parakeet TDT" is really Whisper

**Status: done with option B, 2026-11-30.** The sketch below was checked against `onnx-asr` 0.12.0's source before use. The real calls are `load_model(..., quantization="int8")`, `.with_vad(load_vad("silero"))` and `.with_timestamps()`. Results are per voice segment, with a time for each token relative to the segment. Subtitle lines are built from those token times instead of using the up-to-20-second voice segments directly. See section 8.

- **Option A, do now: make the label honest.** Keep the id `parakeet-tdt-0.6b` so saved records still match. Change its name and description in `STT_MODELS` to something like "Whisper Small (word timestamps)". Update the same claims in [main.py](../app/main.py), the README, the sidebar footer in [Layout.tsx](../frontend/src/components/layout/Layout.tsx) and the Live Editor model dropdown. Remove `optimum` and `onnx` from [requirements.txt](../requirements.txt).
- **Option B, later: use the real Parakeet.** One candidate is the `onnx-asr` package, which runs on CPU without NeMo. This API sketch is untested, so check it against the package's current docs:
  ```python
  import onnx_asr
  model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")
  vad = onnx_asr.load_vad("silero")
  for seg in model.with_vad(vad).recognize(wav_path):
      segments.append(TranscriptionSegment(id=len(segments), start=seg.start, end=seg.end, text=seg.text))
  ```
  The app already produces the 16 kHz mono WAV it expects.

#### C6. No text-to-speech screen

**Status: done, 2026-12-04.** Steps 1–3 were done as written. For step 4, the old page was rewritten in the redesign's layout instead of restyled. It loads voices and languages from the API, offers Auto-detect, and gains a working Pitch slider. See section 8.

1. In [App.tsx](../frontend/src/App.tsx), replace the `/tts` redirect with `<Route path="/tts" element={<TTSPage />} />`.
2. Export `TTSPage` from [pages/index.ts](../frontend/src/pages/index.ts).
3. Add `{ to: "/tts", label: "Text to Speech", icon: "TS" }` to `navItems` in [Layout.tsx](../frontend/src/components/layout/Layout.tsx).
4. The page hasn't been shown since the redesign. Its styles may not match the new layout, and it may not use the current API options. Run `npm run build` and check it in the browser.
5. ~~Once the C4 audio route exists, add a `getTTSAudioUrl` helper to the API client and a Play button on TTS rows in Archive.~~ Done 2026-11-30 as part of C4.

---

## 3. Backend improvement plan

### 3.1 Architecture

- **Job queue for long work.** Turn transcribe, translate, translated-TTS, embed and dub into background jobs.
  - `POST` returns `{job_id}` at once.
  - `GET /api/v1/jobs/{id}` returns status and progress.
  - `GET /api/v1/jobs/{id}/events` streams progress with Server-Sent Events.
  - Start with a single worker thread and an in-process queue. Move to RQ/Celery or arq only if several users need it.
  - Report real progress: Whisper segment callbacks, segments synthesized out of N, and FFmpeg `-progress pipe:1`.
  - Support cancellation.
- **Done 2026-11-26 (see section 8).** **Stop blocking the event loop now.** Before the job queue exists, turn CPU-bound routes into plain `def` or wrap the calls in `run_in_threadpool`. This is a one-day fix for C2.
- **Done 2026-11-26, with PostgreSQL instead of SQLite (see section 8).** ~~Replace dicts and JSON files with SQLite.~~ Use SQLModel or SQLAlchemy. Tables: `projects`, `segments`, `translations`, `artifacts`, `tts_results`, `jobs`.
  - This removes the full-file rewrite on every change, the write races and the filename-recovery heuristics.
  - It also enables pagination, search (FTS5) and segment edits.
- **Done 2026-11-26 with Garage (see section 8); the retention policy is still open.** **One storage layer.** `storage/local.py` exists but nothing uses it. Route all file access through it with fixed subfolders: `sources/`, `subtitles/`, `renders/`, `tts/`, `translation_audio/`. That fixes C3. Add a retention policy that auto-deletes renders older than N days.
- **Lazy model loading with memory limits.** *The lazy `torch` and `whisper` imports were done 2026-12-04 (see section 8); the LRU and the unload endpoint are still open.* Model caches never evict, so Whisper large, NLLB and Supertonic can all sit in RAM at once. Add an LRU with a configurable budget and an `/api/v1/models/{id}/unload` endpoint. Also import `torch` and `whisper` lazily so startup is fast.
- **Done 2026-11-26, completed 2026-12-04 (see section 8).** The JSON cache loading is gone, and tables are created in a `lifespan` handler. Since 2026-12-04 `torch` and `whisper` are imported on first use, and the device is detected in a background thread at startup. **Startup side effects.** Move `load_*_cache()` and directory creation into a FastAPI `lifespan` handler instead of running them at import time. That fixes C9 and lets tests inject a temporary upload directory.

### 3.2 Speech-to-text

- **Done 2026-11-30 with option 1, via `onnx-asr` (see section 8).** **Resolve C1.** Pick one:
  1. Implement real Parakeet TDT 0.6B v3 through an ONNX runtime package such as `onnx-asr` or through NeMo. Check licensing and Windows support first.
  2. Or rename the option to "Whisper Small (word timestamps)" and remove the Parakeet claims and unused deps.
- **Consider faster-whisper** (CTranslate2, already a dependency for NLLB). It is usually much faster than `openai-whisper` on CPU, has built-in VAD and gives word timestamps.
- **Done 2026-12-04.** Use `fp16=True` on CUDA. It was hard-coded to `False`.
- **Return word timestamps and confidence** per segment. They enable karaoke captions, low-confidence highlighting and precise re-timing.
- **Done 2026-12-04, another way.** **Replace moviepy with one FFmpeg call** to extract 16 kHz mono WAV. Both models already decode any audio or video with FFmpeg through Whisper's `load_audio`, so the separate moviepy extraction and pydub conversion were removed instead of replaced. moviepy is no longer a dependency.
- Read limits (max size, formats) from config, and expose them at `GET /api/v1/config` so the frontend stops copying them.

### 3.3 Translation

- Expose more languages. NLLB supports about 200, but only 17 are listed. Mark languages that are subtitle-only (no Supertonic voice) instead of hiding them. *Started 2026-12-04: Chinese was added as the first subtitle-only language (`tts_supported: false`), and translated audio for such a language is refused with a clear message.*
- Allow re-translating a single segment and preserve manual edits on re-translate.
- Add a glossary for terms that must not be translated, such as brand and product names.
- Translate with context. Batch neighbouring segments so short fragments are not translated alone.

### 3.4 Text-to-speech and dubbing

- **Done (C4 and C5, 2026-11-30).** Fix C4 and C5. Store `file_path`, `format` and `size` on each TTS entry, add `GET /api/v1/tts/result/{id}/audio`, and delete the file on DELETE.
- **Done 2026-12-04 (see section 8).** Pitch is validated and then ignored. Either implement it with FFmpeg (`asetrate` + `atempo`, or rubberband) or drop it from the API and UI. Do the same for `instruction`. *Pitch is now applied with FFmpeg for TTS and dubbing. `instruction` was removed, since Supertonic cannot use it.*
- **Done 2026-11-30, except parallel synthesis and the per-segment cache (see section 8).** **Better time fitting (fixes C10).**
  - Time-stretch with FFmpeg `atempo` or rubberband instead of pydub `speedup`, which sounds choppy.
  - When even 2x does not fit, let speech borrow silence from the next gap.
  - Otherwise, return a per-segment warning list instead of cutting audio.
- Synthesize segments in parallel or in batches. Cache per-segment audio by a hash of text, voice and speed, so a re-render only rebuilds changed segments.
- **Done:** the two audio helpers were merged into `audio_fit.py` on 2026-11-30, and the second `safe_remove_file` and `extract_audio_from_video` went with `app/utils/audio_utils.py` on 2026-12-04. Remove the duplicated helpers. `_audio_array_to_segment` and `_fit_audio_to_duration` exist in both media and translation services. `safe_remove_file` and `extract_audio_from_video` each exist twice.

### 3.5 API quality and security

- Use the response models that already exist (`TranscriptionResponse`, `TTSResponse`, `TranscriptionInfo`) as `response_model`.
- **Done 2026-11-26 (storage keys instead of paths; TTS keys hidden since C4).** Stop returning server file paths (`source_path`, `subtitle_paths`, `media_paths`) to the client. Return artifact keys and URLs instead.
- Paginate `/list` and `/tts/list`. Add a lightweight summary listing without full transcript text.
- Add `PATCH /api/v1/transcription/{id}/segments` so edits can be saved (see 4.2).
- **Done 2026-12-04.** CORS: `allow_origins=["*"]` together with `allow_credentials=True` is invalid per the CORS spec and too open. Default to the dev origin and read the list from `.env`.
- Validate uploads by content as well as extension. Probe with `ffprobe` before saving the record.
- **Done 2026-12-04.** Return sanitized error messages. Raw exception text used to leak into `detail`. Messages written for users (bad input, a missing backend) are still passed on; FFmpeg output, storage keys and model errors now only go to the server log.
- **Done (C7, 2026-11-30).** Add a SPA fallback route for C7, and serve `vite.svg` and other root public files.
- **Done 2026-12-05 (S1, see section 8):** the server now listens on 127.0.0.1 by default and warns at startup when it is open to the network. Still open: add optional API-key auth before anyone exposes the server beyond localhost.

### 3.6 Dead code to remove

- **Done 2026-12-04.** `app/utils/audio_utils.py` and most of `app/utils/file_utils.py`, which nothing imports.
- **No longer applies.** `app/storage/local.py`, unless it is adopted as the storage layer in 3.1. It was rewritten as the local storage backend on 2026-11-26.
- Legacy `target_language` and Whisper-translate branches in the dub pipeline, once old clients are gone.

---

## 4. Frontend improvement plan

### 4.1 Structure

- **Done 2026-12-04.** **Delete or merge the four unrouted pages.** `TranscriptionPage`, `TTSPage`, `HistoryPage` and `SubtitleGeneratorPage` hold about 1,400 lines that never render. Salvage `TTSPage` for C6.
- **Split the two big pages.** `LiveEditorPage.tsx` and `DubbingStudioPage.tsx` are each over 1,000 lines. Extract `MediaDropzone`, `TranscriptPanel`, `TranslationPanel`, `VoiceControls`, `Timeline`, `ExportPanel` and `ProjectLibrary`, plus hooks such as `useProject(id)` and `useModelCatalog()`.
- **One source of truth for catalogs.** STT models, voices, TTS languages and translation languages are hard-coded in several pages. The Live Editor even listed `zh`, which translation did not support (fixed 2026-12-04 by adding Chinese to translation as subtitle-only). Load them once from the API, through a context or TanStack Query, and delete the fallback copies.
- **Use TanStack Query for data fetching.** It handles caching, refetch after mutations, loading states and polling job status. It replaces the hand-written `mounted` flags.
- **Split the CSS.** `index.css` is over 2,000 lines. Use CSS modules or co-located files per component, and keep design tokens in one file.

### 4.2 Make the Live Editor an editor

Today the transcript cannot be edited, even though the screen is called Live Editor.

- Inline-edit segment text, start and end. Split and merge segments. Undo and redo. Save with the new PATCH endpoint.
- **Done 2026-12-04.** Click a segment to seek the player. Highlight the active segment from `currentTime`. Today `index === 1` is always highlighted.
- **Done 2026-12-04.** Remove the hard-coded "Speaker_01" and "Introduction" labels until diarization exists (see 6).
- **Done 2026-12-04.** When a project opens from Archive, load the source media from `/transcription/{id}/source`. The endpoint exists, but the editor shows no media.
- **Done 2026-12-04, as a warning.** Warn before the 4,000-character cut in "Run Dubbing Pass", or chunk the text automatically. The limit is now the API's own 5,000 characters, cut on a word boundary.

### 4.3 Replace fake UI signals with real data

| Fake element | Replace with |
|--------------|--------------|
| Random progress bar during transcription | Job progress from Server-Sent Events. *Until the job queue exists: since 2026-12-04, an indeterminate bar with the elapsed time.* |
| Decorative waveform in Live Editor and Studio timeline | Real waveform from wavesurfer.js or server-computed peaks |
| Fixed 00:00–00:40 timeline ruler, first 8 segments only | Scaled ruler from media duration, all segments as blocks, zoom and scroll |
| Dashboard "AI Processing Queue" meters | Live job list with status. *Until then: since 2026-12-04, an "AI Engines" card with Ready or Needs setup per engine, from `/health`.* |
| Dashboard storage meters (count × 8%) | Real disk use per folder from a `/api/v1/storage` endpoint. *Since 2026-12-04: real library figures (transcriptions, translations, renders, uploaded source size, generated speech). Disk use per folder still needs the endpoint.* |
| "Completed" badge on every row | Actual job status, including failed. *Since 2026-12-04: how far each project got (Transcribed, Translated, renders; Audio saved or No audio). Failed jobs need the job queue, since they are not saved today.* |

### 4.4 Dubbing Studio

- Preview and download renders from the persisted media URL. Today the whole video is fetched into a Blob in memory first.
- Show each segment's dub fit, such as "fits", "sped up 1.4x" or "overflow", so users can fix text before rendering.
- Let users regenerate one segment's dub audio instead of the whole track.
- Allow rendering an audio-only project into audio deliverables, such as a dubbed MP3 and an SRT.

### 4.5 UX polish

- **Done 2026-12-04.** Replace `window.confirm` with an in-app confirm dialog. Add toasts for success, copy-to-clipboard and errors.
- **Done 2026-12-04.** Handle clipboard failures, since `navigator.clipboard` rejects outside secure contexts.
- Use a per-panel error state instead of one shared error string.
- Accessibility: use real icons with labels instead of "DB" and "LE" glyph text, check focus styles and colour contrast, and add keyboard shortcuts for the editor (play/pause, next segment, split).
- **Done 2026-12-04.** Make the archive search also match transcript text, not only filename and model.

---

## 5. Quality, tooling and delivery

- **Tests**
  - **Done (C9).** Add a `conftest.py` that sets a temporary `UPLOAD_DIR` before any `app` import (fixes C9).
  - Add unit tests for dub fitting, language normalization and cache recovery.
  - Add API tests for TTS and translation routes with mocked models.
  - Add frontend tests with Vitest and React Testing Library, plus one Playwright smoke test.
- **CI.** A GitHub Actions workflow running ruff, mypy, pytest, `tsc`, ESLint and `vite build` on every PR.
- **Pre-commit fixes. Done 2026-12-04.**
  - Resolved: the bandit hook points to `app/pyproject.toml`, which now exists.
  - Resolved: the mypy hook installs `sqlalchemy[mypy]`, and the app now uses SQLAlchemy.
  - Removed: the hadolint hook, which had no Dockerfile to check. Add it back with the Dockerfile.
  - Kept: `no-commit-to-branch` on `main`. Work now happens on feature branches merged by pull request.
- **Done 2026-12-04. Frontend lint.** The `lint` script calls ESLint, but ESLint and its plugins are not in `package.json`. Add them as devDependencies. Turn `react-hooks/exhaustive-deps` back on, since it is off and hides stale-closure bugs.
- **Dependencies**
  - **Done 2026-12-04:** moved, with `moto`, into `requirements-dev.txt`. Move `pytest`, `httpx` and `pre-commit` into a dev requirements file or a `pyproject.toml` extra.
  - **Done.** Remove `optimum`, `onnx` and `aiofiles` unless C1 option 1 needs them. `optimum` and `onnx` were removed with C1 on 2026-11-30, and `aiofiles` and `moviepy` on 2026-12-04.
  - Pin versions or adopt `uv` with a lockfile.
- **Docker.** Add a Dockerfile with FFmpeg included, a volume for the Hugging Face model cache, and a `docker-compose.yml` with a CUDA variant.
- **README**
  - Update the project tree, which is missing the media, translation and Parakeet services and the page list. *(2026-12-04: only the `utils/` entry and `requirements-dev.txt` were updated.)*
  - **Done 2026-12-04.** Fix the `/dub` example, which still sends `voice=default`.
  - Document the translation endpoints.
  - Choose a license, since the license section is still a placeholder.

---

## 6. New feature suggestions

Ordered roughly by value for a dubbing and subtitle studio.

1. **Vocal and background separation.** Use Demucs to split speech from music and effects before dubbing. The dub then keeps the original soundtrack and removes only the voice. Today it lowers the whole mix, so the original voice still bleeds through.
2. **Speaker diarization.** Use pyannote, or WhisperX alignment plus diarization, for real speaker labels. In the Studio, assign a different voice per speaker.
3. **Full segment editor with waveform timeline.** Drag segment edges on the waveform, use a multi-track view (source, dub, subtitles), mute and solo, and regenerate per segment.
4. **Subtitle styling and standards.** Set font, size, colour, outline, position and max characters per line. Add automatic line breaking and reading-speed (CPS) warnings. Export ASS and TTML in addition to SRT and VTT. Burn-in uses the styling.
5. **Word-level karaoke captions.** Use word timestamps for word-by-word highlighted captions, which are popular for short-form video.
6. **Batch processing.** Drop many files, queue them with one preset (model, target languages, voice), then download all results as one ZIP.
7. **Multi-language export in one pass.** Pick several target languages and render subtitles and dubs for all of them, with one MKV that holds multiple audio and subtitle tracks.
8. **Live microphone transcription.** Stream from the browser mic with chunked or streaming Whisper. This would earn the "Live" in Live Editor.
9. **Optional AI writing tools.** Summaries, chapter markers, titles, keywords and context-aware translation polishing through an LLM. Keep it opt-in, since the app is on-device by design. Run it locally or through a hosted API such as Claude.
10. **More export formats.** Transcript as DOCX, PDF, Markdown or JSON. YouTube chapter timestamps.
11. **Model manager.** Download, update and unload models from the AI Status page. Show disk and RAM use per model and a GPU/CPU toggle.
12. **Projects and search.** Folders and tags, full-text search across all transcripts with SQLite FTS5, and favourites.
13. **Review mode.** Highlight low-confidence words. A reviewer can accept or fix them, with a "reviewed" status per project.
14. **Pluggable TTS engines.** An engine interface so other local TTS models, including ones with voice cloning from a reference clip, can sit next to Supertonic. Add consent checks if cloning is added.
15. **Multi-user mode.** Login, per-user workspaces, storage quotas and an auto-cleanup policy, for running SYNCRA on a shared server.

---

## 7. Suggested roadmap

| Phase | Length | Contents |
|-------|--------|----------|
| 0. Stabilize | about 1 week | **Done 2026-12-04.** C1 decision, C2 threadpool fix, C3–C10, delete dead pages, restore a TTS screen, fix pre-commit and lint deps, safe test fixtures |
| 1. Foundations | 2–3 weeks | PostgreSQL instead of SQLite (done), job queue with SSE progress, FFmpeg-only media path (done), storage layer (done), `/config` endpoint; frontend split into components, TanStack Query, real waveform and timeline, editable and savable segments |
| 2. Studio quality | 3–4 weeks | Vocal separation, better time-stretch with per-segment fit report, subtitle styling and ASS, diarization with voice per speaker, batch and multi-language export |
| 3. Platform | ongoing | Docker and CI, model manager, search and projects, live mic, optional LLM tools, auth and multi-user |

Phase 0 had the best return for the effort. It removed the misleading Parakeet claim, stopped the server from freezing during jobs, and fixed data and archive bugs users could already hit. The job queue is the most valuable next step.

---

## 8. Implementation log

### 2026-11-26: C9 fix, PostgreSQL archive, Garage media storage

**Summary.** Tests can no longer touch the real archive. Archive records moved from two JSON files into PostgreSQL. Media files moved from `uploads/` folders into Garage, a self-hosted S3-compatible object store. FFmpeg and Whisper now work in a per-job scratch folder that is deleted when the job ends. Committed as `5404d23`.

#### C9: tests no longer write to the real archive

- [tests/conftest.py](../tests/conftest.py) sets `UPLOAD_DIR`, `DATABASE_URL` (a throwaway SQLite file), `STORAGE_BACKEND=local`, `LOCAL_STORAGE_DIR` and `WORK_DIR` to a temporary folder before any `app` import. Environment variables take priority over `.env`.
- It refuses to run if settings still point at the repo's `uploads/` folder.
- An autouse fixture gives every test empty tables and an empty storage folder.
- A regression test in [tests/test_db.py](../tests/test_db.py) checks the isolation.
- **Evidence:** before the fix, a test run changed `uploads/transcriptions_index.json`, and the file already held a test record with id `tx1`. After the fix, the file is byte-for-byte unchanged after each test run.

#### Archive records in PostgreSQL

- [app/db.py](../app/db.py) holds the SQLAlchemy engine, the `transcriptions` and `tts_results` tables, and `RecordStore`.
- Each record keeps its existing dict shape as a JSON document (JSONB on PostgreSQL). `id`, `filename`, `created_at`, `is_video`, `model_used` and `model` are also copied into columns for sorting and filtering.
- `RecordStore` behaves like a dict. Reads return fresh copies, so a changed record must be saved with `save_transcription(record)` or `store[id] = record`.
- [app/records.py](../app/records.py) defines the two stores and the save and delete helpers. It has no ML imports, so scripts can use it without loading PyTorch.
- Tables are created at startup in a FastAPI `lifespan` handler in [app/main.py](../app/main.py). There are no Alembic migrations yet.
- Removed: the JSON index files as the app's source of truth, `persist_*_cache`, `load_*_cache`, and the recovery that guessed records from filenames.

#### Media files in Garage (S3-compatible)

- New package [app/storage/](../app/storage/) with one interface and two backends:
  - [s3.py](../app/storage/s3.py) for Garage or any S3-compatible service, using boto3 with path-style addressing.
  - [local.py](../app/storage/local.py) for tests and offline use, with atomic writes and key validation.
- Responses pass `Range` headers through, so video players can seek. Verified with HTTP 206 responses on both backends.
- Key layout, from [keys.py](../app/storage/keys.py):
  ```
  projects/<id>/source/<filename>
  projects/<id>/subtitles/<name>.srt|.vtt
  projects/<id>/audio/translation_<lang>.wav
  projects/<id>/renders/<name>.mp4|.mkv
  tts/<tts_id>.wav|.mp3
  ```
- Deleting a transcription now deletes everything under `projects/<id>/` in one call.
- [workspace.py](../app/storage/workspace.py) gives each job a temporary folder under `WORK_DIR`, which defaults to the system temp folder. It is removed when the job ends. Only scratch copies live there. The permanent copy is in Garage.

#### Service and router changes

| Area | Change |
|------|--------|
| Transcription | The upload is processed in a scratch folder. The source goes to storage only after the model succeeds, and is removed again if saving the record fails. |
| Subtitles | New `save_subtitle()` stores the file and records its key. `write_subtitle_file()` now takes a `dest_dir` and writes a local copy only for FFmpeg. Download filenames no longer start with the transcription id. |
| Renders | `create_subtitled_video`, `create_dubbed_video` and `create_dubbed_subtitled_video` download the source, render, upload, and return the storage key. The combined render reuses the dub from the same scratch folder instead of rendering it twice. |
| Translation audio | Stored at `projects/<id>/audio/translation_<lang>.wav`. This fixes C3. |
| TTS | Audio stored at `tts/<id>.<fmt>`. Entries gained `file_key` and `output_format`, and DELETE removes the audio. This partly fixes C4. |
| Routers | All file responses go through one helper that streams from storage and returns 410 when an object is missing. `/list` and `/tts/list` read newest-first in one query. |
| Health | `/health` now returns `checks.database`, `checks.storage` and `storage_backend`. `status` is `degraded` when either check fails. |

**Compatibility.** Record field names are unchanged, so the frontend needed no changes. The values of `source_path`, `subtitle_paths`, `media_paths` and translation `tts_audio_path` are now storage keys, not filesystem paths. As a side effect, server paths no longer leak to the browser (part of 3.5).

#### Infrastructure and scripts

| File | Purpose |
|------|---------|
| [docker-compose.yml](../docker-compose.yml) | `postgres:17.11-alpine` and `dxflrs/garage:v2.5.0`, bound to 127.0.0.1, with named volumes for data. |
| [deploy/garage/garage.toml.template](../deploy/garage/garage.toml.template) | Single-node Garage config: SQLite metadata engine, `replication_factor = 1`. |
| [scripts/setup_storage.py](../scripts/setup_storage.py) | Creates `.env` and `garage.toml` with random secrets, starts the containers, applies the Garage layout, creates the bucket and access key, and writes the key to `.env`. Safe to rerun. Standard library only. |
| [scripts/migrate_legacy_archive.py](../scripts/migrate_legacy_archive.py) | Copies the old JSON archive and its files into PostgreSQL and Garage. Supports `--dry-run` and `--force`. Never modifies `uploads/`. Skips records whose id is not a UUID: the C9 test record and the C3 phantom entry. |
| [requirements.txt](../requirements.txt) | Added `sqlalchemy`, `psycopg[binary]` and `boto3`, plus `moto[s3]` for tests. |
| [.gitignore](../.gitignore) | Ignores the generated `deploy/garage/garage.toml`, which holds secrets. |
| [README.md](../README.md) | New "Storage: PostgreSQL and Garage" setup section, Docker added to prerequisites. |

New settings in [app/config.py](../app/config.py): `DATABASE_URL`, `STORAGE_BACKEND`, `S3_ENDPOINT_URL`, `S3_REGION`, `S3_BUCKET`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY`, `LOCAL_STORAGE_DIR` and `WORK_DIR`. The defaults point at the Docker services. The old per-folder properties (`source_media_dir`, `tts_output_dir` and so on) were removed.

#### Verification

| Check | Result |
|-------|--------|
| Test suite | 46 passed, up from 13. New tests cover the record store, both storage backends (S3 through `moto`), range requests, unsafe keys, project deletion and the C9 guard. |
| Real archive after tests | Unchanged, compared byte-for-byte against a backup |
| Migration dry run on the real archive | 18 transcriptions, 24 TTS entries, 60 files, 181.7 MB, 0 missing files. Skipped `tx1` and the phantom translation entry. |
| End-to-end run in offline mode (SQLite and local storage, on a copy of the archive) | Migration succeeded, and a second run skipped all records. Health was healthy. Source streaming returned 206. Subtitle download worked. A real FFmpeg soft-subtitle render was uploaded and streamed back. Delete removed all project files. No scratch folders were left behind. |
| Bug found and fixed during that run | Temporary file names repeated the full filename and went past the Windows 260-character path limit. Both backends now use short temporary names. |

**Not verified yet: live PostgreSQL and Garage.** Docker Desktop was not running, and starting it from the session was not permitted.

- The S3 code path is tested against `moto`, an S3 emulator, not against Garage itself.
- The Garage commands in `setup_storage.py` follow the Garage quick-start: `layout assign`, `layout apply`, `bucket create`, `key create` and `bucket allow`. They have not been run against v2.5.0. The script parses `layout show` and `key create` output with regular expressions. If Garage changed that wording, the script stops with the raw output so the key can be copied into `.env` by hand.

**First run on your machine:**

```bash
pip install -r requirements.txt
python scripts/setup_storage.py --capacity 100G
python scripts/migrate_legacy_archive.py --dry-run
python scripts/migrate_legacy_archive.py
python -m app.main        # then open http://localhost:8000/health
```

#### Known limitations and follow-ups

- **Schema changes need Alembic.** `create_all` only creates missing tables. It does not alter existing ones.
- **Every render downloads the source from Garage again.** A small local cache keyed by object key would speed up repeated renders of the same project.
- **Uploads and downloads still pass through the API.** The 50 MB limit and the in-memory Blob downloads in the Dubbing Studio remain (see 4.4). Presigned URLs from Garage would remove both.
- ~~**C2 is still open.**~~ Fixed the same day; see the next entry.
- **Single-node Garage keeps one copy of each file.** Back up the `garage-data` and `postgres-data` Docker volumes.
- **The old `uploads/` folder is no longer read by the app.** Keep it until the migration has been run and checked, then delete it.
- **No assets table yet.** The "one row per file" idea from the storage discussion is replaced for now by the `projects/<id>/` prefix convention.

### 2026-11-26: C2 fix, blocking work moved off the event loop

**Summary.** A long transcription, translation, TTS run or render no longer freezes the server. Other requests, such as `/health`, the Archive list or video streaming, are answered while the job runs. Committed as `1ebea1c`.

#### What changed

- **Worker threads for blocking work.**
  - The upload is still read asynchronously. Audio conversion, the model, the storage upload and the database save then run in a worker thread through `run_in_threadpool`. Upload chunks are also written to disk from a worker thread. See `process_transcription` and the new `_transcribe_saved_upload` in [transcription_service.py](../app/services/transcription_service.py).
  - In [tts_service.py](../app/services/tts_service.py), `process_tts` validates on the event loop, then synthesizes, stores and saves in the new `_synthesize_and_store` in a worker thread.
  - Every route that touches the database, storage, a model or FFmpeg is now a plain `def` function, which FastAPI runs in its thread pool. That covers get, list, source and media streaming, translate, translated audio, subtitles, embed, dub, dub with subtitles, delete, and the TTS result, list and delete routes.
  - The startup checks in [main.py](../app/main.py) also run in a worker thread.
- **A limit on heavy jobs.** The new [app/concurrency.py](../app/concurrency.py) provides `heavy_job()`, a semaphore sized by the new `MAX_CONCURRENT_JOBS` setting, default 1. It wraps model loading and inference, translation, translated-audio generation, every render and every FFmpeg call. Without it, moving work to threads would let several Whisper or FFmpeg jobs compete for the CPU and memory. The semaphore is re-entrant per thread, so a dub render that calls TTS for each segment does not wait on itself.
- **A lock per project.** Records are now saved as whole documents (see the previous entry). So two concurrent requests on the same project could each read the record, change it, and overwrite the other's change. `project_lock(id)` serialises the read, change and save sequence in every route that modifies a record. Lock order is always project lock first, then heavy-job slot, so the two cannot deadlock.
- **Fail fast when Garage is down.** The S3 client now uses a 5-second connect timeout instead of the 60-second default, so an unreachable Garage server no longer ties up a worker thread for minutes.

#### Verification

| Check | Result |
|-------|--------|
| Test suite | 51 passed, 5 new in [tests/test_concurrency.py](../tests/test_concurrency.py) |
| Event loop stays free during a transcription | Tested with a model that takes 1 second. A list request sent during the job returns well before the job ends. |
| Event loop stays free during a render | Same check for the dub route |
| The test catches the old bug | A throwaway test put back the old run-on-the-event-loop behaviour, and the timing check failed as expected. The throwaway test was then deleted. |
| Heavy-job limit | Three concurrent jobs ran one after another with no overlap. A nested use in the same thread did not deadlock. |
| Lost updates | Two concurrent edits to the same record both survived. |
| mypy (strict) and ruff | Pass |

#### Known limitations

- **Waiting jobs occupy thread-pool threads.** A job waiting for a heavy-job slot holds a thread from FastAPI's pool, which has 40 threads. If dozens of heavy requests queue up at once, plain read requests also wait for a free thread. The job queue in 3.1 removes this, because requests then return a job id at once.
- **Long requests can still hit timeouts.** A render still occupies one HTTP request until it finishes, so browser or proxy timeouts still apply to very long renders. The job queue fixes this too.
- **The locks only work inside one process.** Running several API worker processes, for example `uvicorn --workers 4`, would need database-level locking instead.

### 2026-11-30: C3 completed, regression tests and legacy-data repair

**Summary.** The code fix for C3 shipped with the storage move on 2026-11-26. Translated audio goes to `projects/<id>/audio/translation_<lang>.wav`, and nothing rebuilds history from folder contents anymore. This entry adds regression tests and cleans up the legacy data the bug left behind. Committed as `d1f5621`.

#### What the old data looked like

The old `uploads/tts_index.json` holds 16 entries the old app rebuilt from bare audio files. They all have the model "Recovered from uploads", text "Recovered TTS audio: <file>.wav", and a duration and sample rate of 0.

| Kind | Count | What happens on migration |
|------|-------|---------------------------|
| The real C3 phantom: translated Spanish audio for one project, with id `4a1d59a2-…_translation_es` | 1 | Skipped, because its id is not a UUID. That project's own record still points at the audio, which the migration copies to the project's audio folder. |
| Genuine TTS recordings whose text was lost | 15 | **New:** the duration and sample rate are read from the WAV file, and the text becomes "Recovered TTS audio (the original text was not saved)". The audio is copied as before. |

A dry run on the real archive reports 1 phantom skipped and 15 entries repaired. Spot checks of the files gave durations from 0.75 seconds to about 5.5 minutes, at 22,050 or 24,000 Hz.

#### What changed

- **Migration repair.** [scripts/migrate_legacy_archive.py](../scripts/migrate_legacy_archive.py) gained `wav_info()`, which uses the standard library `wave` module, and `repair_recovered_entry()`, plus a `tts_recovered_repaired` count in the summary. MP3 entries get the clearer label but keep their stored duration.
- **Regression tests** in the new [tests/test_c3_translation_audio.py](../tests/test_c3_translation_audio.py):
  - Generating translated audio stores it under the project and creates nothing under `tts/`.
  - The same check through the API: after generating Spanish audio, the TTS history list stays empty, and the translated-audio route returns the WAV.
  - Deleting a project removes its translated audio.
  - Migrating a legacy index with one phantom and one recovered entry skips the phantom and repairs the other with the real duration and sample rate.

#### Verification

| Check | Result |
|-------|--------|
| Test suite | 55 passed, 4 new |
| Real archive after tests | Unchanged, compared byte-for-byte against the backup |
| Migration dry run on the real archive | 18 transcriptions, 24 TTS entries, 1 phantom skipped, 15 entries repaired, 60 files, 0 missing |
| Pre-commit hooks on the changed files | Pass |

#### Not needed

- **No database cleanup.** The migration has not been run yet: there is no `.env` and no database. The phantom therefore never reached the new database, and the migration keeps it out.

### 2026-11-30: C4 completed, TTS audio playback

**Summary.** Saved TTS results can now be played back, including from Archive, and the API no longer exposes internal storage keys. The other half of C4, storing the key and deleting the file with the entry, shipped on 2026-11-26. Committed as `29f45eb`.

#### Backend, in [app/routers/tts.py](../app/routers/tts.py)

- **New route `GET /api/v1/tts/result/{id}/audio`.** It streams the saved WAV or MP3 from storage with the correct content type. It passes `Range` headers through, so the browser player can seek.

  | Situation | Status |
  |-----------|--------|
  | Audio found | 200, or 206 for a byte range |
  | Unknown result id, or a result saved without audio (some legacy entries) | 404 |
  | The record points at audio that is no longer in storage | 410 |

- **Storage keys are hidden.** `GET /result/{id}` and `GET /list` drop `file_key` and add `has_audio: true|false`, so the browser knows whether to offer playback. `output_format` is still returned.
- The detail route now returns a plain dict instead of the Pydantic model. The JSON shape is the same apart from the two fields above.

#### Frontend

- [types/index.ts](../frontend/src/types/index.ts): `TTSCacheEntry` gained optional `has_audio` and `output_format`.
- [api/client.ts](../frontend/src/api/client.ts): new `getTTSAudioUrl(id)`.
- [ArchivePage.tsx](../frontend/src/pages/ArchivePage.tsx): TTS rows with audio get a **Play** button. It opens an audio player under the row's name and changes to **Hide player**. One player is open at a time, playback errors show in the page's error banner, and deleting a playing entry closes its player.
- [index.css](../frontend/src/index.css): one `.archive-audio` rule for the player.

#### Verification

| Check | Result |
|-------|--------|
| Test suite | 61 passed, 6 new in [tests/test_tts_api.py](../tests/test_tts_api.py) |
| Full round trip | Audio returned by `POST /synthesize` is byte-identical to what `GET /result/{id}/audio` returns later |
| Range requests | 206 with the requested bytes |
| MP3 entries | Served as `audio/mpeg` |
| Errors | 404 for an unknown id or missing audio, 410 for an object gone from storage, 404 after delete with the object removed |
| Storage keys hidden | `file_key` absent from the list and detail responses, and `has_audio` correct |
| mypy (strict), ruff, prettier | Pass |
| Frontend | `tsc --noEmit` and `vite build` pass. Not tried in a browser. |

#### Known limitations

- The 15 legacy "recovered" TTS entries play once migrated, because their files are copied. Legacy entries whose file was never found have no audio and show no Play button.
- The Dashboard still lists TTS results without playback.

### 2026-11-30: C5 fixed, TTS language auto-detection

**Summary.** Text-to-speech with no language, or with "Auto", now detects the language from the text instead of always using English. An explicit language always wins. Detection also became more reliable. Committed as `a747051`.

#### Causes found

1. **The request handler forced English.** `process_tts` normalized an empty language to `"en"` before `synthesize_audio` could detect anything.
2. **"Auto" did not mean detect.** The alias table mapped `"auto"` to `"na"`, Supertonic's unknown-language fallback, even though the route documents "Auto/empty for auto-detection".
3. **Detection was weak.** A single Korean, Japanese or Chinese character anywhere decided the language, so English text containing one Korean word was read as Korean. Arabic, Cyrillic, Greek, Devanagari and Vietnamese were never detected, although Supertonic supports them.

#### What changed, in [app/services/tts_service.py](../app/services/tts_service.py)

- **New `resolve_language(language, text)`.** Empty, `"auto"`, `"auto-detect"` and similar values detect from the text. Anything else is normalized as before, so an explicit choice is never overridden. Both `process_tts` and `synthesize_audio` use it, so the API, dubbing and translated audio behave the same.
- The `"auto"` → `"na"` alias was removed. `"unknown"` and `"fallback"` still map to `"na"`.
- **`detect_language()` counts letters per writing system and picks the dominant one.**

  | Dominant script | Result |
  |-----------------|--------|
  | Hangul | `ko` |
  | Kana, or kana mixed with kanji | `ja` |
  | Chinese characters only | `na`, since Chinese is not supported by Supertonic |
  | Arabic | `ar` |
  | Devanagari | `hi` |
  | Greek | `el` |
  | Cyrillic | `uk` when Ukrainian-only letters (і ї є ґ) appear, otherwise `ru` |
  | Latin | `vi` when Vietnamese-only letters appear, otherwise `en` |

- The history entry now records the resolved language, for example `ko`, instead of `en`.

#### Frontend

- [LiveEditorPage.tsx](../frontend/src/pages/LiveEditorPage.tsx): the Output Language list gained an **Auto-detect** option, which sends an empty language. The default selection is unchanged.

#### Verification

| Check | Result |
|-------|--------|
| Test suite | 92 passed, 31 new in [tests/test_tts_language.py](../tests/test_tts_language.py) |
| Detection | 14 cases: every supported script, Ukrainian vs Russian, Vietnamese, mixed text where the dominant script wins, and text with no letters |
| Resolution | Empty, missing and "auto" variants detect. Explicit codes and names such as "Spanish" win over detection. Unknown codes fall back to `na`. |
| API | Korean text with no language, an empty language or "Auto" is synthesized and stored as `ko`. An explicit `en` stays `en`. |
| Direct calls, as used by dubbing | `synthesize_audio` with `None` or `"auto"` detects Japanese and Russian |
| mypy (strict), ruff, prettier, `tsc` | Pass |

#### Known limitations

- **Latin-script languages other than Vietnamese are not told apart.** Spanish, German, French and the others fall back to English when detecting. Choose the language explicitly for them. A statistical detector such as `lingua-py` could close this gap at the cost of a new dependency.
- **Bulgarian text is detected as Russian**, since both use Cyrillic without distinctive letters.

### 2026-11-30: C7 fixed, deep links work in production

**Summary.** With the built frontend served by FastAPI, refreshing or sharing a link such as `/editor/<id>`, `/studio/<id>` or `/archive` now loads the app instead of returning 404. Committed as `d8d704b`.

#### What changed, in [app/main.py](../app/main.py)

- **The old `/` route is replaced by one fallback route.** It is registered last, so every real API, docs and health route still wins. It answers `GET` and `HEAD`:

  | Request | Answer |
  |---------|--------|
  | A real file in the build, such as `vite.svg` or `Logo/V2/...png` | The file, with its media type |
  | Any other page path, such as `/editor/<id>` | `index.html` with `Cache-Control: no-cache`, so a new build is picked up on the next load. The React router then shows the right page. |
  | A path that looks like a file (has an extension) but does not exist | 404. Answering with `index.html` would hide broken asset links behind a blank page. |
  | `api/…`, `assets/…`, `docs/…`, `redoc/…`, `health`, `openapi.json` with no matching route | 404 JSON, as before |
  | A path that resolves outside the build folder (`..`, encoded `%2e%2e`, a drive path such as `C:/…`) | 404 |
  | No build present | `/` returns the API info JSON as before. Other paths return 404. |

- The hashed `assets/` bundles keep their dedicated static mount. The separate `/Logo` mount from the "fix: Mount logo" commit is no longer needed, because the fallback serves every file in the build, the logo included.
- `create_app()` takes an optional `frontend_dist` folder, so tests can use a temporary build.

#### Verification

| Check | Result |
|-------|--------|
| Test suite | 118 passed, 26 new in [tests/test_spa_fallback.py](../tests/test_spa_fallback.py) |
| Deep links | `/`, `/editor`, `/editor/<id>`, `/studio/<id>`, `/archive`, `/status` and unknown pages return the app. `HEAD` works. |
| Build files | `vite.svg`, the logo PNG and a JS bundle are served with the right types |
| Missing files | 404 for a missing asset, image, logo or `favicon.ico`, never the app page |
| API and docs | Unknown `api/` and `docs/` paths return JSON 404s. `/api/v1/list`, `/health`, `/docs` and `/openapi.json` still work. |
| Path traversal | Four escape attempts, including encoded and Windows drive paths, return 404 and never the file outside the build |
| No build | `/` returns the API info, and pages return 404 |
| Real build in `frontend/dist` | Deep links load the app, the logo and favicon are served, the bundle referenced by `index.html` loads, and missing files and API paths return 404 |
| mypy (strict), ruff | Pass |

#### Known limitations

- **Two status codes changed for wrong methods.** Both are covered by a test.
  - `POST` to an unknown path, such as `/api/v1/typo`, now returns 405 instead of 404, because the fallback matches every path for `GET` only.
  - `GET` on a POST-only API route, such as `/api/v1/transcribe`, now returns 404 instead of 405, because the fallback is a full match and refuses `api/` paths.

  Clients only see this when calling the API wrongly.
- **No browser test yet.** The checks above use the test client. A Playwright smoke test that reloads a deep link would cover the real browser path (see section 5).

### 2026-11-30: C8 fixed, honest health check

**Summary.** `/health` now reports the device Whisper really uses, the models the services really offer, and whether each dependency is present. The AI Status page shows the results, with a fix for anything missing. Committed as `65de836`.

#### What changed

- **New [app/health.py](../app/health.py)** builds the report. `/health` in [main.py](../app/main.py) just returns it.

  | Field | Before | Now |
  |-------|--------|-----|
  | `device` | `settings.DEVICE`, always `"cpu"` | The device detected with torch at startup, `"cuda"` or `"cpu"` |
  | `stt.available_models` | Hard-coded list | Read from the transcription service |
  | `checks` | `database`, `storage` | Also `ffmpeg`, `whisper`, `supertonic` and `translation` (needs both `ctranslate2` and `transformers`) |
  | `problems` | Not present | One `{check, fix}` entry per failed check, with a one-line fix |
  | `status` | `degraded` only for database or storage | `degraded` when any check fails |

- **Backends are checked without being imported.** `find_spec` is used, so `/health` stays fast and never loads a model.
- The startup banner printed by `python -m app.main` also shows the detected device. A comment on `settings.DEVICE` notes that the setting does not choose the device.
- `/health` still always answers 200, so the Dashboard and Status page keep showing the details when something is missing.

#### Frontend

- [types/index.ts](../frontend/src/types/index.ts): `HealthResponse` gained `checks`, `problems` and `storage_backend`.
- [StatusPage.tsx](../frontend/src/pages/StatusPage.tsx):
  - The Runtime card shows the storage backend.
  - A new **Dependencies** card lists each check with an OK or Missing badge, followed by the fix for each missing one.
- [index.css](../frontend/src/index.css): a `badge danger` style and the fix list style.

#### Verification

| Check | Result |
|-------|--------|
| Test suite | 128 passed, 10 new in [tests/test_health.py](../tests/test_health.py) |
| Healthy case | Every check true, no problems, status `healthy` |
| Device | With `settings.DEVICE="cpu"` and CUDA detected, the report says `cuda` |
| Model lists | Match the transcription and TTS services exactly |
| Failures | Missing FFmpeg, Whisper, Supertonic, `ctranslate2`, `transformers` or unreachable storage each give `degraded` and exactly one problem with its fix |
| Real report on this machine, in offline mode | Status `healthy`, every check true, device `cpu`, and all six speech models listed |
| mypy (strict), ruff, prettier, `tsc`, `vite build` | Pass |

#### Known limitations

- **A backend counts as present when it is installed.** Whether its model files are downloaded and load correctly is only found out on first use. Probing that would make `/health` slow.
- **`/health` always answers 200.** A container orchestrator that needs a failing status code would need a separate strict endpoint that returns 503 when degraded.

### 2026-11-30: C10 fixed, dubs no longer lose words

**Summary.** Dubbed lines that are longer than their subtitle now play in full whenever there is room. When there is not, they are sped up without a change in pitch, and only as a last resort are they shortened. Every shortened line is reported instead of being cut silently. Committed as `29ffa3d`.

#### What was wrong

- **The old fitter cut speech.** It sped speech up with pydub's chunk-based `speedup`, which sounds choppy and only works up to 2x, and then sliced the audio to the subtitle slot. A line 2x too long kept half its words, and a line more than 2x too long kept only the slot length.
- **The silence was never used.** The silence between a line's subtitle end and the next line's start was never used.
- **The last translated line was also cut.** pydub's `overlay` silently drops audio past the end of the base track. That track ended at the last subtitle, so the last translated line was cut too.
- **The code existed twice.** Identical copies lived in the media and translation services.

#### What changed

- **New [app/services/audio_fit.py](../app/services/audio_fit.py)**, used by both the video dub and the translated audio. Each line goes through these steps:
  1. It plays at normal speed if it ends before the next line starts.
  2. Otherwise it is time-stretched with FFmpeg `atempo`, which keeps the pitch, up to `MAX_TEMPO = 1.5`. Without FFmpeg it falls back to pydub's speedup.
  3. Only if it is still too long is it shortened, with a 60 ms fade-out, and recorded in the report.
- **`build_speech_track()` places every line at its start time**, grows the track when a line runs past its end, and returns a fit report. Translated audio may let the last line run up to 2 s past the final subtitle. A video dub stays within the video length.
- **The fit report** records which lines were sped up or cut and by how much, with each line's start and text: `lines`, `sped_up`, `cut`, `max_tempo` and `details`.
  - Translated audio saves it as `tts_fit_report` on the translation. It is kept when the text is re-translated but the audio is not regenerated.
  - Each dub render saves it under `dub_reports[<track>]` on the project. A dub that reuses saved translated audio reuses that audio's report.
  - `POST /dub/{id}` and `POST /dub/{id}/subtitle` return the counts in `X-Dub-Lines-Sped-Up` and `X-Dub-Lines-Cut`.
- The old `_fit_audio_to_duration` and `_audio_array_to_segment` copies were removed from both services.

#### Frontend

- [types/index.ts](../frontend/src/types/index.ts): new `FitReport` type, plus `tts_fit_report` on translations and `dub_reports` on projects.
- [pageUtils.ts](../frontend/src/pages/pageUtils.ts): `describeFit()` gives a one-line summary such as "2 lines sped up, 1 cut short". `describeCutLines()` gives a tooltip listing the cut lines with their times.
- **Live Editor:** the translation status reads, for example, "audio generated (1 line sped up)", and hovering lists any cut lines.
- **Dubbing Studio:** the project strip shows "Dub timing: …" for the selected track, using the last render or the saved translated audio.

#### Verification

| Check | Result |
|-------|--------|
| Test suite | 143 passed, 15 new in [tests/test_audio_fit.py](../tests/test_audio_fit.py) |
| Regression | 2 s of speech in a 1 s slot with 2 s of free time now plays in full at normal speed. The old fitter kept 1 s. |
| Fitting rules | Unchanged when it fits; uses the gap first; sped up 1.25x when needed; capped at 1.5x with the overflow reported; never less room than its own slot when subtitles overlap |
| Last line | Translated audio keeps a 2.5 s last line in full. A video dub caps it at the video end and reports the cut. |
| Pitch | Real FFmpeg stretch of a 440 Hz tone by 1.25x gives 1,600 ms ± 40 ms, still at 440 Hz. A plain speed-up would give 550 Hz. |
| No FFmpeg | Falls back to pydub and still shortens |
| Full dub render through the API | A tiny generated video, with one line 1.5 s long in a 1.2 s gap, gives 200, `X-Dub-Lines-Sped-Up: 1`, `X-Dub-Lines-Cut: 0`, and the report saved on the project |
| Translated audio | The report is saved on the translation, with the line's text |
| mypy (strict), ruff, prettier, `tsc`, `vite build` | Pass |

#### Known limitations

- **Speech may continue past its subtitle into the following silence.** That is usually more natural than speeding up, but speech and subtitles can be slightly out of step in those gaps.
- **Lines are still synthesized one at a time, and every render synthesizes all of them again.** Parallel synthesis and a per-line cache, from section 3.4, are still open.
- **The Studio shows only a summary.** Showing fit status next to each line, so text can be fixed before rendering, belongs with the segment editor in section 4.4.

### 2026-11-30: C1 fixed with the real NVIDIA Parakeet (option B)

**Summary.** The "Parakeet TDT 0.6B v3" option now runs NVIDIA Parakeet TDT 0.6B v3. Until now it silently ran Whisper small. The model runs with ONNX Runtime through `onnx-asr`, so it needs neither NeMo nor a GPU. Committed as `be1d357`.

#### How it works, in [app/services/parakeet_service.py](../app/services/parakeet_service.py)

1. **Decode.** Any audio or video file is decoded to 16 kHz mono with FFmpeg, through Whisper's `load_audio`. Uploaded WAV files are therefore never converted in place, and formats `onnx-asr` cannot read directly, such as float WAV, MP3 and MP4, work.
2. **Recognise.** `onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", quantization="int8")` runs with Silero voice activity detection and token timestamps. The model is loaded once per process, under a lock. The first use downloads it from Hugging Face: about 670 MB in int8, or 2.5 GB at full precision with `PARAKEET_QUANTIZATION=` (empty).
3. **Build subtitle lines.** Tokens are joined into words, using the leading space as the word boundary, with absolute times. Words are grouped into lines that end at a sentence end once at least 1 s long, and never exceed 6 s or 84 characters. A voice segment without token times stays one line.
4. **Language.** Parakeet detects the spoken language itself but does not report it, and translation needs the source language. When none is given, Whisper tiny detects it from the first 30 s, which takes about 4 s. A given language is checked against Parakeet's 25 languages (bg, cs, da, de, el, en, es, et, fi, fr, hr, hu, it, lt, lv, mt, nl, pl, pt, ro, ru, sk, sl, sv, uk).

#### Other changes

| Where | Change |
|-------|--------|
| [transcription_service.py](../app/services/transcription_service.py) | The duplicate Parakeet loader and cache were removed, and the model description was corrected. An unsupported Parakeet language or model now returns **400 before the upload is processed**. A missing backend returns **501** with the install command. |
| [config.py](../app/config.py) | New `PARAKEET_QUANTIZATION` setting, default `int8` |
| [health.py](../app/health.py) and the Status page | New `parakeet` check, which tests that `onnx_asr` is importable, with a fix hint |
| [requirements.txt](../requirements.txt) | Removed `optimum[onnxruntime]` and `onnx`, which nothing used. Added `onnx-asr[cpu,hub]>=0.12.0` and `onnxruntime>=1.18.1`. |
| [main.py](../app/main.py) API description and [README.md](../README.md) | Describe the real model, its languages and its download size, and credit Parakeet and onnx-asr |

`onnx-asr` 0.12.0 was released on 2026-07-15 and is pinned as the minimum. It works with the installed `onnxruntime` 1.24.4.

#### Verification

| Check | Result |
|-------|--------|
| Test suite | 174 passed: 30 new in [tests/test_parakeet.py](../tests/test_parakeet.py), plus 1 new health test for the new check |
| What the tests cover, using fake model output in onnx-asr's real result shape | Token-to-word joining with absolute times; sentence, duration and width breaks; short sentences kept together; lone boundary tokens; segments without token times; running ids; the 25 languages and rejected ones (ja, zh, ko, ar, hi, vi); model aliases; Whisper never being called for the Parakeet option; language detection skipped when a language is given; missing backend → `ParakeetUnavailableError`; and through the API, 200 with Parakeet output, 400 for `language=ja` without running the model, and 501 for a missing backend |
| **Real model**, on the first 60 s of the Spanish talk "RAG avanzado con HyDE, CRAG y GraphRAG" from the archive | The download completed. The language was detected as `es`. It gave 22 lines, the longest 5.52 s and the widest 83 characters, with accurate text such as "Bienvenidos a un nuevo Deep Dive." |
| Speed on this 8-core CPU, for the same 60 s clip | Parakeet int8 with voice detection: 29.9 s. Whisper tiny language detection: 4.1 s. For comparison, Whisper small, which the old fake ran, took 46.8 s, and Whisper base took 18.1 s. |
| mypy (strict), ruff, prettier, `tsc` | Pass |

#### Known limitations

- **Slower than expected on this CPU.** Parakeet int8 ran at about 2x real time here. That is faster than the Whisper small it replaces, but slower than Whisper base. Full precision might be faster on CPUs without fast int8 instructions. That was not tested, because it needs the 2.5 GB download.
- **Some lines are very short.** When a width or duration break falls just before a sentence end, the sentence's last word can become a short line of its own, for example "brutal." at 0.5 s. A smarter break rule, preferring commas and avoiding one-word lines, would help.
- **Old archive entries are mislabelled.** Transcriptions created before this change with the "Parakeet" option were really made by Whisper small. Their records still say `parakeet-tdt-0.6b`.
- **Only Parakeet's 25 European languages are supported.** Other languages must use Whisper. The API rejects them for Parakeet with a clear message. Since 2026-12-04 the Live Editor also hides Chinese, Japanese and Korean while Parakeet is selected.
- **Language detection loads Whisper tiny** (72 MB, downloaded on first use). Choosing the language in the Live Editor skips it.

### 2026-12-04: C6 fixed, Phase 0 quick wins and cleanup

**Summary.** Text-to-speech has its own screen again. Pitch now works. CORS, error messages, Whisper precision and startup time were fixed. Dead code, unused pages and unused dependencies were removed. This closes Phase 0. Nothing is committed yet.

#### C6: Text to Speech screen

- [App.tsx](../frontend/src/App.tsx) routes `/tts` to the page instead of redirecting to the editor. [pages/index.ts](../frontend/src/pages/index.ts) exports it, and the sidebar in [Layout.tsx](../frontend/src/components/layout/Layout.tsx) gains a **Text to Speech** entry.
- [TTSPage.tsx](../frontend/src/pages/TTSPage.tsx) was rewritten in the redesign's two-column layout:
  - Text, up to 5,000 characters, with a counter.
  - Voice, language and format. Voices and languages come from the API, with built-in lists as a fallback. **Auto-detect** sends an empty language, so the C5 detection runs.
  - **Speed** and **Pitch** sliders.
  - An output card with a player, duration, voice, language and a download button, plus the engine's description.
  - A link to the Archive, where every result can be replayed (C4).
- The old object URL is released when a new result replaces it, and when the page is left.
- New `.tts-*` rules in [index.css](../frontend/src/index.css).

#### Pitch and `instruction`

- New `shift_pitch()` in [audio_fit.py](../app/services/audio_fit.py). FFmpeg runs `asetrate`, `aresample`, then `atempo`, so the pitch changes and the length stays the same. 2.0 is one octave up and 0.5 one octave down.
- `synthesize_audio()` in [tts_service.py](../app/services/tts_service.py) applies it inside the heavy-job slot. Standalone TTS and dubbing both get it, because the dub routes already passed `pitch` through. A pitch of 1.0 never calls FFmpeg. Any other pitch without FFmpeg returns **501** with a fix hint, before synthesis starts.
- `instruction` was removed from the synthesize route, the services, `TTSRequest`, `TTSCacheEntry`, the frontend client and the types. Supertonic cannot follow instructions, and the model metadata already said `supports_instructions: false`. Old clients that still send the field are not rejected; FastAPI ignores unknown form fields. Old records with the key still load, because Pydantic ignores extra fields.

#### API quality (3.5)

| Change | Where |
|--------|-------|
| **CORS.** The default is now `http://localhost:3000` and `http://127.0.0.1:3000` with credentials off, instead of `*` with credentials on. The dev server proxies `/api` and the built app is served by FastAPI, so normal use is same-origin anyway. Other origins go in `.env` as a JSON list. | [config.py](../app/config.py), [.env.example](../.env.example) |
| **Render errors.** The new `_render_failure()` maps errors for the three render routes. Bad input stays 400 with its message. A missing translation backend or FFmpeg (new `FFmpegNotFoundError`) is 501. A missing source is 410. A storage object that is gone is 410 **without its key**. Anything else, including FFmpeg's stderr, is a generic 500, and the details go to the `syncra` log. | [routers/transcription.py](../app/routers/transcription.py), [media_service.py](../app/services/media_service.py) |
| **Transcription errors.** A file FFmpeg cannot decode is now **400** "Could not read audio from this file", instead of a 500 that showed the raw error. A missing FFmpeg gets its install hint. Everything else is a generic 500 and is logged. | [transcription_service.py](../app/services/transcription_service.py) |
| **TTS and translation model errors.** Load and synthesis failures no longer append the exception text. | [tts_service.py](../app/services/tts_service.py), [translation_service.py](../app/services/translation_service.py) |

Messages written for users, such as "Unsupported translation language" or the Parakeet language list, are unchanged.

#### Speech-to-text (3.1, 3.2)

- **Lazy imports.** `torch` and `whisper` are imported on first use. The device comes from a cached `get_device()` instead of the module constant `DEVICE`. The `lifespan` handler detects the device in a background thread and prints it, so the server answers at once and `/health` has the device soon after. The device line left the startup banner, because printing it there would import torch before the server starts.
- **Half precision on CUDA.** `fp16=get_device() == "cuda"`.
- **No moviepy and no conversion step.** Whisper and Parakeet both decode the upload, audio or video, with FFmpeg through Whisper's `load_audio`. `extract_audio_from_video`, `convert_to_wav` and `_prepare_audio` were removed. Whisper used to decode a WAV that had just been converted, so one decoding pass per job is gone.

#### Languages

- **Chinese** (`zh`, NLLB `zho_Hans`) was added to translation as subtitle-only (`tts_supported: false`). Whisper's Chinese transcripts can now be translated. The Live Editor already lists only TTS-ready languages as targets. `generate_translation_tts_audio` refuses subtitle-only languages with a 400.
- The Live Editor's transcription language list hides Chinese, Japanese and Korean while Parakeet is selected. Switching to Parakeet with one of them selected resets the choice to Auto-detect.

#### Cleanup (3.6, 4.1, 5)

| Removed or changed | Detail |
|--------------------|--------|
| `app/utils/audio_utils.py` | Deleted. Nothing imported it, and it held the second copies of `extract_audio_from_video` and the moviepy code. |
| `app/utils/file_utils.py` | Trimmed to the two functions in use, `safe_remove_file` and `sanitize_filename`. |
| `TranscriptionPage`, `HistoryPage`, `SubtitleGeneratorPage` | Deleted, about 1,060 lines that never rendered. Their routes already redirected. Their CSS rules were left for the CSS split in 4.1. |
| [requirements.txt](../requirements.txt) | Removed `moviepy` and `aiofiles`. Moved `pytest`, `httpx`, `moto[s3]` and `pre-commit` to the new [requirements-dev.txt](../requirements-dev.txt), which includes the runtime file. |
| [.pre-commit-config.yaml](../.pre-commit-config.yaml) | Removed the hadolint hook. The install line now points at `requirements-dev.txt`. |
| [package.json](../frontend/package.json) | Added ESLint 9, the React, hooks, jsx-a11y and import plugins, and the TypeScript parser and plugin as devDependencies, with an updated lockfile. The `lint` script dropped `--ext`, which flat config rejects. |
| [eslint.config.mjs](../eslint.config.mjs) | `react-hooks/exhaustive-deps` is on again, as `warn`. Lint uses `--max-warnings 0`, so a warning fails it. |
| Hook dependencies | The Archive and Studio loaders are now `useCallback`s, and their effects list them. The Live Editor's empty segment list is a shared constant, so `transcriptItems` is not rebuilt on every render. |
| [README.md](../README.md) | The `/dub` example uses `language` and `voice=M1`. The TTS example shows `pitch`. Added dev requirements, the TTS audio endpoint, the new screen, and the `utils/` tree entry. |
| [main.py](../app/main.py) | The API description mentions pitch and drops the removed Subtitle Generator tab. |

#### Verification

| Check | Result |
|-------|--------|
| Test suite | 195 passed, 3 skipped, up from 172 passed and 2 skipped. 24 new tests, 23 of them run, in [tests/test_tts_pitch.py](../tests/test_tts_pitch.py) and [tests/test_api_hardening.py](../tests/test_api_hardening.py). One health test now patches `get_device`. |
| What the new tests cover | Pitch applied after synthesis with the duration recomputed; pitch 1.0 never touches FFmpeg; 501 without FFmpeg; the exact FFmpeg filter chain; `instruction` no longer stored; CORS allows the dev origin and refuses others; four render error kinds mapped without leaking a path or storage key; the embed route; decode failure → 400; missing FFmpeg → install hint; generic 500 hides details; `fp16` only on CUDA, with video passed straight to Whisper; `get_device` asks torch; importing `app.main` imports neither torch nor Whisper (in a subprocess); Chinese translation and its refused audio |
| Skipped | The 3 tests that need a real FFmpeg, including the new pitch test that checks a 440 Hz tone comes out at 660 Hz. **FFmpeg is not installed on this machine**, so they did not run. |
| ruff 0.11.12 (the pre-commit version), ruff format | Pass |
| mypy 1.16.0 strict | 3 errors, in `db.py` and in `tts_service._normalize_generated_audio`. HEAD reports the same 3, so they come from the newer numpy and SQLAlchemy stubs in the test environment, not from this change. |
| `tsc --noEmit`, `npm run lint` (with the hooks rule on), Prettier, `vite build` | Pass. ESLint linted all 15 frontend files. Before the fix, the hooks rule found 2 warnings. |
| Smoke run of the real app, local storage and SQLite, with the new build | `/tts` serves the app. The TTS models route lists 32 languages. The translation catalog lists Chinese as subtitle-only. The synthesize info no longer lists `instruction`. A preflight from `localhost:3000` is allowed without credentials. torch was not imported. |

The tests ran in a throwaway venv with only the light dependencies. This checkout had no `.venv` and no `node_modules`, and Node.js was not installed, so a portable Node 22 was used for the frontend checks.

#### Known limitations

- **Not tried in a browser.** The TTS page, the Parakeet language filter and the Studio and Archive hook changes passed type checks, lint and the build only.
- **Pitch was not run through a real FFmpeg here.** The filter chain is tested with a mocked FFmpeg; the real-FFmpeg test skips on this machine.
- **ESLint 9 is past its support window.** It matches the pre-commit hook (v9.28). Move both to ESLint 10 together.
- **The license is still a placeholder.** Choosing one is the owner's decision.
- **Dubbing a Chinese original track** still synthesizes with Supertonic's unknown-language fallback, as before. Only translated audio refuses subtitle-only languages.
- **The TTS page keeps its own language labels**, a fifth copy of the catalog. One source of truth is still item 4.1.

### 2026-12-04: frontend fixes that need no new backend

**Summary.** The fake progress, highlights, labels, meters and badges were replaced with real information. The Live Editor plays an Archive project's media, and clicking a line plays from there. Deletes ask in an in-app dialog, results show as toasts, copying works on plain-HTTP addresses, and the Archive search finds words in transcripts. Nothing is committed yet.

#### Shared feedback

- New [components/feedback/Feedback.tsx](../frontend/src/components/feedback/Feedback.tsx). `<FeedbackProvider>` wraps the app in [App.tsx](../frontend/src/App.tsx), and `useFeedback()` gives every page two functions:
  - `confirm(options)`, which returns a promise and opens a native modal `<dialog>`. The dialog traps focus, closes on Escape and dims the page. Focus starts on Cancel, and a destructive choice is styled as such.
  - `notify(message, tone)`, which shows a toast in a polite live region. Success toasts last 3.5 s and errors 7 s. At most four are shown, and each can be dismissed.
- New `copyText()` in [pageUtils.ts](../frontend/src/pages/pageUtils.ts). It uses `navigator.clipboard` where the browser allows it, and falls back to the older copy command elsewhere, for example when the app is opened by LAN IP over HTTP. It returns whether the copy worked, and the page shows a success or failure toast.

#### Live Editor ([LiveEditorPage.tsx](../frontend/src/pages/LiveEditorPage.tsx))

| Before | Now |
|--------|-----|
| A progress bar that grew at random up to 92% | An indeterminate bar and "Transcribing for 00:12", since the request reports no progress. It respects reduced-motion settings. |
| The second segment always highlighted | The segment under the playhead is highlighted, for the original and every translation. The panel scrolls itself to keep it in view during playback, without scrolling the page. |
| Segments could not be clicked | Clicking a line plays from its start. Each time stamp is also a button, for keyboard users. Selecting text to copy does not move the player. |
| "Speaker_01" and "Introduction" on every line | Removed until diarization exists. |
| No media for a project opened from the Archive | Its stored source plays, with video or audio chosen from the record. If the source is gone from storage, the picker says so. |
| "Run Dubbing Pass" silently cut the text at 4,000 characters | A note under the controls shows the length. The button asks before speaking only the first 5,000 characters, the API's limit, and cuts on a word boundary. |
| Copy Text failed silently outside secure contexts | Uses `copyText()` with a toast. |

#### Dashboard ([DashboardPage.tsx](../frontend/src/pages/DashboardPage.tsx))

- **Status badges.** "Completed" on every row is replaced by how far the project got: renders, "Translated (n)" or "Transcribed", and "Audio saved" or "No audio" for TTS results.
- **Library & Usage.** The meters at count × 8% are replaced by real figures: transcriptions, translations, rendered videos, the total size of uploaded source media, and generated speech as clips and total length.
- **AI Engines.** The "AI Processing Queue", whose meters were always full, became a card with one row per engine: speech recognition, translation, voice synthesis, FFmpeg, and archive and storage. Each row is Ready or Needs setup, from the `/health` checks, and the card links to AI Status.

#### Archive ([ArchivePage.tsx](../frontend/src/pages/ArchivePage.tsx)) and Studio

- Delete uses the confirm dialog. The dialog says what is removed, for example "the transcript, its translations, subtitles, renders and the source media". A toast confirms the delete.
- Search also matches the transcript, every translation and the full TTS text. When the match is in the text and not the name, the row shows an excerpt around it. The list of all items is now built once per load instead of on every keystroke.
- The Studio's subtitle preview Copy button uses `copyText()` with a toast.

#### CSS ([index.css](../frontend/src/index.css))

- Added styles for the dialog, toasts, the danger button, the indeterminate bar, clickable segments and time buttons, the long-text note, the Archive excerpt, and the engine summary.
- Removed the speaker row, queue item and coloured meter rules, which nothing uses anymore.

#### Verification

| Check | Result |
|-------|--------|
| `tsc --noEmit`, `npm run lint` (hooks rule on, zero warnings), Prettier, `vite build` | Pass |
| Browser run in Microsoft Edge (Playwright), against the real backend with local storage, SQLite and one seeded project with a 6 s tone and three timed lines | 26 checks passed, with no console errors |
| Dashboard | No "Completed" badge; the real stage badge; five engine rows; the uploaded size shown |
| Live Editor | The Archive project's source loads; no speaker labels; nothing highlighted before playback; clicking the third line seeks to 4.00 s and highlights it; the time button seeks from the keyboard; Copy Text shows a toast and the clipboard holds the transcript |
| Archive | Searching a word from the transcript shows the row and an excerpt; a non-matching word hides it; Delete opens the dialog with focus on Cancel; Escape keeps the item; confirming deletes it and shows a toast |
| Progress, with the transcription request held for 2.5 s | The indeterminate bar and "Transcribing for 00:01" appear with no percentage, and disappear when the result arrives |
| Long transcript, 6,499 characters | The note shows; the dialog asks first; Cancel sends nothing; confirming sends 4,999 characters, ending on a whole word |

No backend files changed, so the backend tests were not rerun.

#### Known limitations

- **Still open in section 4:** the decorative waveforms, the Studio's fixed timeline, real job progress and failed-job status, which need the job queue, disk use per folder, which needs a `/storage` endpoint, per-panel errors, and the accessibility items.
- **Errors are still banners.** Toasts are used for results and copying. Errors stay in each page's banner until per-panel errors (4.5) are done.
- **The dubbing pass still speaks one chunk.** Automatic chunking would need the audio of several requests joined in the browser; the Dubbing Studio already renders whole transcripts.

### 2026-12-05: S1 fixed, the API no longer listens on the network by default

**Summary.** The server defaulted to `HOST=0.0.0.0`, and the API has no login. Anyone on the same network, such as the same Wi-Fi, could list, download and delete the whole archive. The 2026-12-04 CORS fix does not help here, because CORS only limits browsers on other websites; `curl` and scripts ignore it. The server now listens on `127.0.0.1` unless the owner opts in. Nothing is committed yet.

#### What changed

| Where | Change |
|-------|--------|
| [config.py](../app/config.py) | `HOST` defaults to `127.0.0.1`, with a comment on when to use `0.0.0.0`. |
| [scripts/setup_storage.py](../scripts/setup_storage.py) | The `.env` it generates had `HOST=0.0.0.0`, which would have overridden the safe default. It now writes `HOST=127.0.0.1`. |
| [main.py](../app/main.py) | New `network_exposure_warning()`. `python -m app.main`, which the start scripts use, prints a warning under the banner when `HOST` is not a loopback address. The warning says what is at risk and how to close it. |
| [vite.config.ts](../frontend/vite.config.ts) | The dev proxy targets `127.0.0.1:8000` instead of `localhost:8000`. The API listens on IPv4 only, and `localhost` can resolve to the IPv6 address `::1` first. |
| [README.md](../README.md), [.env.example](../.env.example) | The sample `.env` and the uvicorn command use `127.0.0.1`. A "Network access" note explains how to open the server to other devices, and the risk. |
| [main.py](../app/main.py) | The background "Device: ..." line is now one write, so it no longer runs into uvicorn's log line. |

No `.env` exists in this checkout, so no local setting had to change. An existing `.env` created earlier by `setup_storage.py` still says `HOST=0.0.0.0`, and the startup warning now points it out.

#### Verification

| Check | Result |
|-------|--------|
| Test suite | 204 passed, 3 skipped, 8 new in [tests/test_network_exposure.py](../tests/test_network_exposure.py) |
| What the new tests cover | The default is `127.0.0.1` with no `.env`; `HOST=0.0.0.0` from the environment still works; loopback addresses (`127.0.0.1`, `127.0.1.1`, `localhost`, `::1`) give no warning; `0.0.0.0`, `::` and a LAN address do, and the warning names the address and the fix |
| Real start through `app.main.main()` (local storage, SQLite, torch stubbed) | uvicorn reported `http://127.0.0.1:8000`, and no warning was printed. `/health` on `127.0.0.1` returned 200. The same port on this machine's LAN address, `192.168.2.121`, refused the connection. |
| Vite dev server on port 3000 | `/health` and `/api/v1/list` through the proxy returned 200 |
| ruff, ruff format, `tsc`, ESLint, Prettier | Pass. mypy shows only the 3 known errors from the newer stubs (see the 2026-12-04 entry). |

#### Known limitations

- **There is still no login.** Anyone who sets `HOST=0.0.0.0` exposes everything. Optional API-key auth (3.5) is the next step for network use.
- **`uvicorn app.main:app --host 0.0.0.0` bypasses the warning**, because it does not go through `main()`. The README now shows `127.0.0.1` in that command.
