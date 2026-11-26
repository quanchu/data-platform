# Standalone prototypes

Both notebooks contain their implementation inline and import no `src`,
`data_platform`, notebook utilities, or other notebooks. Run each top to bottom
in a fresh Python 3.14 kernel with the project's `.venv` dependencies.

1. [End-to-end LLM segmenter](01_segmenter.ipynb): splits Markdown into indexed
   blocks with protected quotations and lists, sends the complete article in one
   LLM request, validates one heading string per block, and reconstructs Markdown
   from untouched block text. Empty strings continue sections; H2 headings start
   new sections. No TextTiling, embeddings or separate classification pass.
2. [Claimify](02_claimify.ipynb): source parsing, schemas, prompts, Jev decisions,
   Luna generation, concurrent validation, bounded repairs and traces.

The setup switches control live calls and exports. Existing enabled switches
are preserved; set `run_live=False` and `save_output=False` for offline inspection.
Offline fixtures exercise the pipelines without provider requests. Enable
`run_live` and rerun subsequent cells for real inference. The project `.env` is loaded without
replacing existing environment variables; credentials are never displayed.

The segmenter reads `.data/article-en-01.md` and uses `openai:gpt-6-luna` by
default. One document normally takes one model call, with up to two additional
attempts for invalid output. The complete request must fit the model context;
there is no automatic chunking. Reconstruction normalizes blank-line separators.
Source wording stays unchanged. Recognized plain section labels such as
`ABOUT VINGROUP` are promoted to `## ABOUT VINGROUP` in place, without duplicate
labels or an extra model call. Model boundary decisions require manual review.

To connect the notebooks:

1. Run the segmenter live and review its output. Enable `save_output`, then rerun
   the export cell to write `.data/prototype/segmented.md`.
2. In Claimify, set `input_path = OUTPUT_DIR / "segmented.md"` and run in a fresh
   kernel. Its default input remains `.data/segmented/article-en-01.md`.
3. Claimify can export `.data/prototype/claims.json`.

Claimify requires one Markdown H1 and at least one nonempty H2 section. The
segmenter preserves unformatted source titles verbatim; format those manually
before extraction if necessary. Existing files require `overwrite=True`.

The notebooks are independent snapshots; package changes do not update them.
Claimify's two output retries and one semantic repair are separate limits.
Its global concurrency limit defaults to 20 across both providers.
