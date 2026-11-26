# Task notebooks

Run notebooks 01–05 in order, using the project Python kernel. Notebooks 06
and 07 are independent workflows. Each task
loads explicit files and never reruns earlier model stages. Defaults use
`.data/article-en-01.md`; optional exports go under `.data/structured/`.

1. Segmentation: recognize source headings and select boundaries.
2. Headings: generate and manually review factual headings; export reviewed JSON.
3. Extraction: extract assertions and inspect audits.
4. Retrieval: load incoming/reference extraction files and save evidence candidates.
5. Comparison: judge saved candidate pairs without rebuilding the index.
6. Benchmark: independently evaluate the synthetic benchmark manifest.
7. [Claimify](07_claimify.ipynb): extract standalone claim text using Jev decisions
   and OpenAI generation, with up to 20 concurrent calls. Starts from
   `.data/segmented/article-en-01.md`; change `input_path` to use another file.
   Exports optionally to `.data/claimify/claims.json`, a separate Claimify format
   that cannot be passed directly to notebooks 04–05.

Live calls default to enabled. Set `run_live=False` for offline inspection.
Saving defaults to disabled. After reviewing a result, enable `save_output` and
rerun the export cell only. Existing outputs require `overwrite=True`.
The same incoming/reference extraction defaults are a consistency check, not a
conflict-detection benchmark. Configure distinct versions to test changed facts.

Each live task displays an elapsed-time counter refreshed once per second.
Structured model stages show active-stage elapsed time, completed stages, and
locally observed validation retries. The final display records completion, failure,
or cancellation; the counter does not estimate time remaining or speed up calls.
Existing structured result `.runs` retain per-stage model latency and provider usage.
Claimify displays elapsed wall time during execution and per-sentence stage usage
after completion. Its timer omits structured stage counters because Claimify uses
a different event format.

## Standalone prototypes

[prototype/](prototype/README.md) contains separate segmenter and Claimify
notebooks with all implementation code inline and no imports from `src`.
Both default to offline checks; live inference and file exports are opt-in.
