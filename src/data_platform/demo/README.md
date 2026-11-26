# Digest demo

A two-step workspace for turning an article into reviewed claims:
**Segment article → Extract claims**.

## Start

```sh
uv sync --extra demo
uv run python -m data_platform.demo
```

Open <http://127.0.0.1:8765>. Use `--port 8767` for another local port,
`--data /path/to/articles` for another input folder. Credentials load from `.env` without replacing
existing environment variables. The header reports whether OpenAI and TypeSafe
credentials are configured, not whether those services are reachable.

## Use

1. Choose a Markdown file from `.data`, open a local file, paste an article, or
   choose **Try an example**. The source is directly editable.
2. Select **Segment article**. One LLM request selects boundaries and headings;
   invalid output permits two corrective retries. Plain section labels such as
   `ABOUT VINGROUP` become H2 headings in place. No embeddings are used.
3. Review the result as **Preview** or **Markdown**. **Continue to claims** copies
   the result into the editable source and selects the extraction step.
4. Select **Extract claims**. Claimify requires one H1 title and nonempty H2
   sections. The server validates this before starting model requests. You may
   also load a prepared document and go directly to this step.
5. Review the numbered claims and expand sentences needing review. **Run details**
   contains progress events and the complete result JSON, including stage traces.

The default generation model is `openai:gpt-6-luna`; Claimify decisions use
`typesafe:jev-latest`. Expand **Model settings** to change models, Claimify's
concurrency limit (default 20), optional question/context, or the save folder.
All inference uses the existing Python APIs. The UI and backend support segmentation and Claimify. Alternative segmentation
methods remain available through the Python APIs and the segmentation endpoint.

## Runs and files

**Stop** cancels the active run and waits for cleanup. Source editing and workflow
switching are disabled while a run is active. Progress streams live, with status
polling as recovery when the event stream disconnects. The elapsed timer measures
the current page session, not a reconstructed historical duration.

**Download** saves segmented Markdown or Claimify JSON to the browser's download
location. **Save locally** explicitly writes `run.json`, `result.json`, and (for
segmentation) `result.md` under `.data/demo-results/<run-id>/`. A custom folder
can be chosen in settings. Nothing saves automatically, and saved run directories
are not overwritten. The UI shows the actual saved paths.

The URL includes `?run=<id>`. Reloading restores an in-memory run or an explicitly
saved run in the default result folder. Unsaved history is limited to 12 runs.
Runs exported to custom folders are not automatically rediscovered on restart.
Local `.data` contents are ignored by Git; bundled examples work on a fresh clone.

Markdown preview is served in a sandboxed iframe. Raw HTML and remote images are
disabled; model outputs and claim text are inserted as text, never executable HTML.
The server binds to loopback and rejects cross-origin writes.

## Verify

```sh
uv run python -m unittest discover -s tests -v
node tests/test_demo_frontend.cjs
node tests/test_demo_lifecycle.cjs
```

Tests cover injected model calls, source-heading formatting, request validation,
source/result persistence, cancellation, event deduplication, stale-run isolation,
and status recovery. Browser verification can use an injected executor via
`create_app(executor=...)`; real provider quality requires a separate live run.
