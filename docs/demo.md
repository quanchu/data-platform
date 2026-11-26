# Demo quickstart

```sh
uv sync --extra demo
uv run python -m data_platform.demo
```

Open <http://127.0.0.1:8765>.

1. Choose an article, open a Markdown file, or click **Try an example**.
2. Click **Segment article** and review the result as preview or raw Markdown.
3. Click **Continue to claims**, review the editable source, then **Extract claims**.
4. Review the claims and any sentence-level failures. Download the result or use
   **Save locally** for an explicit server-side export.

The interface has just two steps. Model settings and run details are collapsed
until needed. Segmentation uses one end-to-end LLM pass; Claimify uses Jev for
judgments and Luna for generation by default. Models use server credentials.
Plain section headings such as `ABOUT VINGROUP` are formatted as H2 in place.

**Stop** cancels the current run. Inputs remain locked until cleanup finishes.
The run URL supports refresh and reopening saved results from the default folder.

See the [demo guide](../src/data_platform/demo/README.md) for models, data folders,
saving, lifecycle behavior, and verification commands.
