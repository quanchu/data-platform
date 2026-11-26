# Source-grounded, in-memory APIs

These APIs separate segmentation, heading review, extraction, retrieval, and
comparison. They do not write files, load `.env`, maintain a cache, or require
`ClaimStore`. Existing Claimify, segmenter, and ClaimStore APIs remain available.

## Python workflow

```python
from data_platform.digest.structured import (
    Config,
    prepare_document,
    segment_document,
    generate_document_headings,
    render_document,
    extract_structured_claims,
    build_evidence_index,
    retrieve_evidence,
    compare_claims,
)

config = Config(batch_size=20, max_input_tokens=24000, language="en")
document = prepare_document(markdown, source="article-reference")
document = await segment_document(document, backend="texttiling")
# Alternative: backend="llm", model=configured_model
headed = await generate_document_headings(
    document, model=configured_model, config=config
)
print(render_document(headed))

# Review headed.sections here. To edit without changing boundaries:
sections = list(headed.sections)
i = next(i for i, section in enumerate(sections) if section.kind == "prose")
sections[i] = sections[i].model_copy(update={"heading": "Reviewed heading"})
reviewed = headed.model_copy(update={"sections": sections})

extraction = await extract_structured_claims(
    reviewed,
    analysis_model=analysis_model,
    extraction_model=extraction_model,
    config=config,
    audit=False,
)
index = await build_evidence_index(
    reference_documents,
    reference_extractions,
    embedding_model=embedding_model,
)
candidates = {
    claim.id: await retrieve_evidence(claim.text, index, top_k=20)
    for claim in extraction.assertions
}
comparison = await compare_claims(
    extraction.assertions,
    candidates,
    model=comparison_model,
    config=config,
)
```

Models accept the existing Pydantic AI model names or injected model objects.
Embeddings accept its embedding models. No credentials are needed for TextTiling.
Review is the caller's responsibility; there is no approval state machine.

## Contracts and limits

- `PreparedDocument.markdown` always contains the original source. Blocks,
  sections, publication metadata, and evidence use half-open Python character
  offsets into that string. IDs are local to a document, not revision identities.
- Lists (including their colon introduction), tables, code, and nested structures
  remain intact. Each independently detected standalone quotation is isolated,
  even for the same speaker. Quote/attribution detection is the existing
  conservative English/Vietnamese heuristic, not a speaker-identification model.
- Both segmenters use the same blocks. The LLM must cover them in order, once,
  without combining structural or quotation blocks. TextTiling reuses legacy
  scoring, masks code, snaps boundaries to block edges, and returns gap
  similarity/depth diagnostics when enough tokens exist. The new API has no
  four-paragraph cap; legacy behavior retains it.
- Existing Markdown headings remain source evidence; the immediately following
  section inherits its source heading and does not get a duplicate. Generated headings are
  separate fields. Frames retain subject, predicate, value, modality, negation,
  time/scope, attribution, and original evidence. English/Vietnamese patterns
  preserve those qualifiers. Unsupported or non-factual frames have review flags.
  Models must supply the appropriate predicate inflection; rendering is not a
  general grammar engine. Editing headings does not rerun segmentation.
- Extraction targets are prose sentences and table body rows. Table headers,
  neighboring sections (including across headings), and publication metadata are
  context. Code, lists, HTML, and other unsupported extraction blocks are reported
  explicitly, even though segmentation preserves them.
- Two calls per batch: factual selection/reference resolution, then assertions
  with complete retained/excluded element accounting. Default maximum is 20 units;
  batches shrink for the selection input budget. An oversized individual unit or
  extraction pass raises `InputBudgetError`; source is never truncated.
- Budgets conservatively count UTF-8 bytes of instructions, serialized input, and
  output schema, plus 1,024 bytes of overhead. This avoids tokenizer downloads and
  file caches and may reject text that a provider tokenizer would fit. Configure
  a suitable budget for the chosen model. Provider output limits still apply.
- The extraction schema restricts element references and exclusions to selected
  element IDs for that batch. Already-excluded source targets remain in selection
  results and are not sent back as element exclusions. Batches with no selected
  elements skip extraction.
- Local checks cover spans, IDs, coverage, duplicates within a batch, unresolved
  status, and conservative number/date normalization. Dates retain year (`YYYY`), month (`YYYY-MM`), or day
  (`YYYY-MM-DD`) precision without inventing missing components. Ambiguous values retain
  `normalized=None`. Local checks cannot prove semantic entailment or detect all
  subjective content. `audit=True` adds a batched semantic evaluation; results
  remain available even when an audit flags them.
- Model output validation permits one corrective retry. Model-backed stages
  expose model identity, prompt hash, available usage (including retries), and
  latency in `.runs`. The index and retrieval matches also expose embedding runs.
  An embedding run's hash identifies its document/query input mode, not a prompt.
- Retrieval combines local BM25 and global dense section/assertion rankings with
  reciprocal rank fusion. It does not filter on changed values, dates, or places.
  Assertion matches include source-section context. Identical source evidence is
  deduplicated. `retrieve_evidence` returns a list-compatible `RetrievalMatches`
  with `.runs`; the reusable index is not changed by queries.
- Comparison accepts either a common evidence collection or an assertion-ID to
  candidates mapping. Every supplied pair gets only its IDs, verdict (`conflict`, `no_conflict`, or
  `uncertain`), and conflict type (null unless conflicting). The model does not
  generate citations, offsets, or explanations. Original evidence remains input
  context. Comparison JSON no longer includes `claim_spans`, `evidence_spans`, or
  `reason`; regenerate older comparison exports before loading them.
  Missing candidates appear separately. Only exact structured equivalence skips
  a model call. Unresolved assertions do not use that shortcut. Multiple conflict
  decisions remain available. Batches contain at most 20 pairs and shrink to fit.

## File runners

Run from an installed checkout, using `uv run python` or `.venv/bin/python`:

```sh
python scripts/run.py segment article.md --backend texttiling --output prepared.json
python scripts/run.py headings prepared.json --model openai:gpt-6-astra --output headed.json
# Review/edit the separate heading fields in headed.json.
python scripts/run.py extract headed.json --analysis-model openai:gpt-6-astra --model openai:gpt-6-astra --output claims.json
python scripts/run.py compare claims.json --evidence reference-claims.json --output comparisons.json
```

`segment` and `headings` also accept `--format markdown` for display/export. Keep
JSON for subsequent stages so original offsets and provenance are retained.
All commands accept `--max-input-tokens`, `--batch-size`, `--output`, and
`--overwrite`. Headings additionally accept `--language en|vi`. Extraction accepts
`--audit`, `--audit-model`, and `--audit-explanation-model`. Comparison accepts `--embedding-model` and `--top-k`.

Without `--output`, results go to stdout. Saving uses exclusive creation; existing
files require `--overwrite`. Only scripts load `.env` and perform file I/O.

## Comparative benchmark

`benchmark.run_benchmark(cases, ...)` accepts in-memory `BenchmarkCase` objects.
Each case has `id`, original-document `family`, query `markdown`, a `corpus` mapping
source IDs to Markdown, and `gold` conflicts with source spans and conflict type.
`pair_mappings` and `edit_spans` are optional evaluation-only fields. Source IDs
should be opaque; do not encode labels in article text or identifiers.

The five arms are:

1. `legacy`: existing Claimify, assertion-only dense top-k, individual judgments.
   A deterministic H1/H2 formatting adapter supplies Claimify's required structure
   and maps evidence offsets back to source; it adds no factual content.
2. `one_pass`: one-pass structured extraction, the same dense retrieval and judge.
3. `alignment`: whole-document dense retrieval, lexical passage alignment, then
   judgment of passages that differ. Alignment derives differences from source
   text, never supplied edit spans.
4. `improved`: two-pass extraction, hybrid retrieval, batched judgments.
5. `correct_evidence`: separate diagnostic with gold evidence candidates; never
   pooled with ordinary inference arms.

All ordinary inference receives only `InferenceCase(id, markdown, corpus)`.
Family hashes produce deterministic train/test groups, keeping siblings together.
Reports include aggregate and per-split conflict precision/recall, observed-type
macro F1, evidence recall, input-pair provenance character IoU (not model citation accuracy), missing candidates,
model calls, available tokens (including embeddings), wall latency, and exact
prediction stability across fresh repeated runs. Small fixture sets may have an
empty split. There is no tuning step. Embedding calls are also counted separately.
Provider-side prompt caching is not controlled by this application; usage fields
retain provider cache accounting where available. The adapter computes legacy prompt hashes from the unchanged stage instructions.

```sh
python scripts/benchmark.py tests/fixtures/structured-benchmark.json \
  --analysis-model openai:gpt-6-astra --extraction-model openai:gpt-6-astra \
  --comparison-model openai:gpt-6-astra --repeats 2 --output report.json
```

The manifest accepts inline cases (see the synthetic fixture), or
`markdown_path` and `corpus_paths` resolved relative to the manifest. Use
`--arms legacy one_pass alignment improved` to omit the diagnostic.
The command above makes real configured model calls; provider-free harness tests
use injected function/embedding models:

```sh
python -m unittest discover -s tests -p test_structured.py -v
```

The external dataset and label mapping are unavailable. Synthetic fixtures verify
mechanics and leakage boundaries, not model accuracy or superiority of an arm.

## Task notebooks and plain source headings

See [the six task notebooks](../../../../notebooks/README.md). They use explicit
JSON handoffs, optional exclusive exports, and preserve original source offsets.
`segment_document(..., heading_model=...)` classifies candidate source headings
before either backend groups blocks. LLM segmentation defaults to its model;
TextTiling without a heading model stays offline and reports unresolved candidates
in diagnostics. Confirmed headings suppress duplicate generated headings.
`render_document(document, format_source_headings=True)` formats plain headings
in the rendered view without editing source evidence.

Extraction splits oversized second-pass selections by target without repeating
selection calls. Audit requests also split when needed. A single target or audit
item whose required context cannot fit still raises `InputBudgetError`.

Numeric normalization supports decimal/grouped digits, exact English scale words
(hundred, thousand, million, billion), and number words zero through twenty.
Unsupported or ambiguous numeric expressions retain their original text and unit,
with `normalized=None` and a `normalization_note` shown in the extraction notebook.
This does not remove the assertion or its qualifiers. Known conversions that change
the quantity still fail validation. Errors identify the stage and offending value.

Extraction prompts select and express underlying claims directly. Generic invented
wrappers such as “the source states” are discouraged in selection, extraction, and
audit. Explicit speaker attribution and modality remain intact; subjective praise
is excluded rather than converted into a report-about-the-source claim. This is a
semantic instruction, not a regex that strips words from evidence or assertions.

Normalization-evidence spans with incorrect offsets can be re-anchored only when
the exact supplied quote occurs once within the supplied target/context evidence.
A repair is recorded in `normalization_note`; original source text is unchanged.
Ambiguous, paraphrased, or out-of-context quotes still fail validation. Numeric
conversions and directly stated ISO dates do not require extra normalization
evidence. Error messages identify the assertion field, quote, and supplied offsets.


### Decision audits with Jev

```python
extraction = await extract_structured_claims(
    reviewed,
    analysis_model="openai:gpt-6-luna",
    extraction_model="openai:gpt-6-luna",
    audit=True,
    audit_model="typesafe:jev-latest",
    audit_explanation_model="openai:gpt-6-luna",
)
```

Set `TYPESAFE_API_KEY` for Jev and the corresponding extraction/explanation
provider credentials. Notebook 03 and the runner check the TypeSafe key before
extraction starts. Notebook 03 keeps auditing enabled and displays direct claims
before its flagged-claim audit table.

Both new arguments are optional. Omitting both retains the existing prose audit
using `analysis_model`; `audit=False` makes no audit or explanation calls.
Providing either enables fixed-choice decisions, with `analysis_model` used when
`audit_model` is omitted. Without `audit_explanation_model`, flagged items receive
short category labels rather than generated explanations.

Jev answers required enum fields mapped locally to known assertion IDs. Categories
are `supported`, `unsupported`, `lost_qualification`, `changed_attribution`,
`subjective_content`, `invented_source_wrapper`, and `uncertain`. The optional
`issue_category` field extends the existing `assertion_id`, `supported`, and
`reason` fields; old JSON still loads. `uncertain` has `supported=False` to request
review, and is not a proven contradiction. Auditing never changes assertions,
attribution, or source evidence.

Only flagged assertions go to the explanation model, with complete ID validation.
All-supported batches make no explanation call. Both stages honor batch size and
input budgets, split on budget overflow, and retain original evidence/context.
An oversized single item fails visibly. Provider failures propagate without
fallback. `.runs` records `audit_decisions` and `audit_explanations` separately,
including calls/tokens in `usage` and wall latency in `latency_seconds`.

Selection/extraction batching and concurrency are unchanged. This change targets
audit costs; it does not establish monetary savings or a runtime improvement.


Notebook 05 uses `typesafe:jev-latest` for comparison and checks `TYPESAFE_API_KEY`
before calling it. `compare_claims(..., model="typesafe:jev-latest")` asks one
fixed-choice question per pair, choosing no conflict, uncertain, or a conflict
type. IDs and the compact result objects are assembled locally. Jev never
produces IDs, citations, or explanations. Configured decision-model instances
use the same path. Other model providers retain the existing compact JSON path.
Input-budget splitting, exact-equivalence shortcuts and missing-candidate reporting
remain in place; Jev calls are recorded as `compare_decisions` in `.runs`.
This switch has not been benchmarked for live latency or semantic accuracy.
