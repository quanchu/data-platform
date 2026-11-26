# Documentation

The repository contains two workflows: segment Markdown, then extract claims.

- [Project setup](../README.md)
- [Demo quickstart](demo.md)
- [Notebooks](../notebooks/README.md)
- [End-to-end LLM segmenter](../src/data_platform/digest/segmenter/llm_e2e/README.md)
- [TextTiling segmenter](../src/data_platform/digest/segmenter/texttiling/README.md)
- [Claimify](../src/data_platform/digest/claimify/README.md)

## API reimplementation specifications

- [Segmenter](reimplementation/segmenter.md): source parsing, protected content,
  lexical/semantic boundaries, LLM headings, rendering, concurrency, and tests.
- [Claimify](reimplementation/claimify.md): schemas, prompts, sentence-level state
  transitions, validation, bounded repairs, concurrency, and source coordinates.

The detailed guides document in-memory APIs. File I/O, credentials, optional
exports and user interfaces belong to callers.
