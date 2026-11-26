# Notebooks

Run with the project's Python 3.14 environment.

1. [Segmenter](01_segmenter.ipynb): end-to-end LLM boundaries and headings. Reads
   `.data/article-en-01.md` (or a tiny example if absent); optional Markdown export
   goes to `.data/segmented/article-en-01.md`.
2. [Claimify](02_claimify.ipynb): reads the segmented file, extracts standalone
   claims, and shows sentence outcomes and stage traces. Optional JSON export goes
   to `.data/claimify/claims.json`.

Review the segmentation output before extraction. Claimify requires one H1 title
and nonempty H2 sections. Configure input paths, `run_live`, and `save_output` in
notebook setup. Saving refuses existing files unless `overwrite=True`.

[prototype/](prototype/README.md) contains the same two workflows with all code
inline and no imports from `src`. Each runs in its own kernel.

The shared `utils.py` provides environment setup and an elapsed-time display.
