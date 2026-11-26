# Data platform

Python APIs for **Markdown segmentation and Claimify extraction**, with a local
demo and notebooks. These are the repository's two supported workflows.

## Setup

Python 3.14 or later is required.

```sh
uv sync --extra demo
```

Set `OPENAI_API_KEY` and `TYPESAFE_API_KEY` in your environment or local `.env`.
The library does not load credentials automatically; the demo and notebooks do.
For optional TF-IDF or local sentence embeddings, use `uv sync --extra demo --extra offline`.

## Workflow

1. Segment Markdown into sections using the end-to-end LLM segmenter, lexical
   TextTiling, or semantic TextTiling.
2. Review the headings, then extract standalone claims using Claimify.

```python
from data_platform.digest.segmenter.llm_e2e import llm_segment
from data_platform.digest.claimify import extract_claims

segmented = await llm_segment(
    article_markdown, model="openai:gpt-6-luna", format_source_headings=True
)
result = await extract_claims(segmented)
```

Claimify requires one H1 title and nonempty H2 sections. Its defaults are Jev for
decisions and Luna for text generation, with up to 20 concurrent calls. Each claim
contains text, section/sentence indices, and original sentence offsets into the
Markdown passed to extraction. Source-support checks are not external fact checks.

## Demo and notebooks

```sh
uv run python -m data_platform.demo
```

Open <http://127.0.0.1:8765>. Choose an article or bundled example, segment it,
review the Markdown, and continue to claims. Downloads and local saves are explicit.
See the [demo guide](src/data_platform/demo/README.md).

- [01 · Segmenter](notebooks/01_segmenter.ipynb)
- [02 · Claimify](notebooks/02_claimify.ipynb)
- [Standalone prototypes](notebooks/prototype/README.md), with implementation code inline

Local article files and generated outputs belong in `.data/`; only its `.gitkeep`
is tracked. Add your own `.data/article-en-01.md` or use a bundled demo example.

## Documentation

- [End-to-end LLM segmentation](src/data_platform/digest/segmenter/llm_e2e/README.md)
- [TextTiling](src/data_platform/digest/segmenter/texttiling/README.md)
- [Claimify](src/data_platform/digest/claimify/README.md)
- [Documentation and reimplementation guides](docs/README.md)

## Checks

```sh
uv run python -m unittest discover -s tests -v
node tests/test_demo_frontend.cjs
node tests/test_demo_lifecycle.cjs
```

Provider calls are replaced with injected models in the automated tests. Live
quality evaluation is separate and explicitly enabled.
