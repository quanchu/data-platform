"""In-memory comparative evaluation; gold data never enters ordinary inference."""

import hashlib
import time
from difflib import SequenceMatcher

from pydantic import Field

from .._async import ordered_map
from ..claimify import extract_claims
from ..claimify import prompts as legacy_prompts
from .comparison import compare_claims
from .document import prepare_document, segment_document
from .extraction import extract_one_pass, extract_structured_claims
from .models import (
    Assertion,
    Config,
    Record,
    RunMetadata,
    Span,
    StructuredExtractionResult,
)
from .retrieval import build_evidence_index, retrieve_evidence

ARMS = ("legacy", "one_pass", "alignment", "improved", "correct_evidence")


class InferenceCase(Record):
    """Benchmark input containing only source documents available at inference time."""

    id: str
    markdown: str
    corpus: dict[str, str]


class GoldConflict(Record):
    """Human-labeled conflict type and matching source intervals for evaluation."""

    evidence_source: str
    conflict_type: str
    query_span: Span
    evidence_span: Span


class BenchmarkCase(Record):
    """Source case, family split identity, and evaluation-only conflict annotations."""

    id: str
    family: str
    markdown: str
    corpus: dict[str, str]
    gold: list[GoldConflict] = Field(default_factory=list)
    # Kept solely for reporting; never copied into InferenceCase.
    pair_mappings: dict = Field(default_factory=dict)
    edit_spans: list[Span] = Field(default_factory=list)


class Prediction(Record):
    """Predicted conflict with the compared input spans used for localization scoring."""

    evidence_source: str
    conflict_type: str
    query_spans: list[Span]
    evidence_spans: list[Span]


class ArmResult(Record):
    """One benchmark arm result with predictions, retrieval provenance, usage, and latency."""

    case_id: str
    arm: str
    predictions: list[Prediction]
    retrieved: dict[str, list[Span]]
    runs: list[RunMetadata]
    latency_seconds: float
    missing_candidates: list[str]


def family_split(cases, *, test_fraction=0.2):
    """Assign entire case families deterministically to train or test using a stable hash."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    result = {"train": [], "test": []}
    for case in cases:
        value = int(hashlib.sha256(case.family.encode()).hexdigest()[:8], 16) / 2**32
        result["test" if value < test_fraction else "train"].append(case.id)
    return result


def _empty(document, assertions=(), runs=()):
    """Wrap existing assertions and runs in an otherwise empty structured extraction."""
    return StructuredExtractionResult(
        document=document,
        targets=[],
        selections=[],
        assertions=list(assertions),
        excluded_elements=[],
        unsupported=[],
        runs=list(runs),
    )


async def _legacy(document, analysis_model, extraction_model):
    # Claimify requires H1/H2. Build a formatting-only view and map its claim
    # offsets back to untouched source; no model-generated heading or gold data.
    """Adapt legacy Claimify output to structured assertions with original document offsets."""
    title = next(
        (s.text.strip().lstrip("# ") for s in document.sections if s.kind == "title"),
        "Source document",
    )
    title = title.splitlines()[0]
    view = (
        f"# {title}\n\n" + "".join(s.text for s in document.publication_metadata) + "\n"
    )
    mappings = []
    subtitle = "Source evidence"
    for section in document.sections:
        if section.kind in {"title", "metadata"}:
            continue
        if section.kind == "heading":
            subtitle = section.text.strip().lstrip("# ").splitlines()[0]
            continue
        view += f"## {subtitle}\n\n"
        start = len(view)
        view += section.text
        mappings.append((start, len(view), section.start))
        view += "\n\n"
    if not mappings:
        return _empty(document)
    result = await extract_claims(
        view, decision_model=analysis_model, generation_model=extraction_model
    )
    claims = []
    for i, claim in enumerate(result.claims):
        left, _right, original = next(
            (a, b, c) for a, b, c in mappings if a <= claim.start < claim.end <= b
        )
        start, end = original + claim.start - left, original + claim.end - left
        claims.append(
            Assertion(
                id=f"a{i}",
                element_ids=[],
                text=claim.text,
                predicate="source_statement",
                arguments={"statement": claim.text},
                evidence=[
                    Span(start=start, end=end, text=document.markdown[start:end])
                ],
            )
        )
    # Reconstruct the unchanged legacy stage prompt for comparable provenance.
    runs = [
        RunMetadata(
            stage=s.stage,
            model=s.model or "unknown",
            prompt_hash=hashlib.sha256(
                {
                    "filter": legacy_prompts.FILTER,
                    "clarify": legacy_prompts.CLARIFY,
                    "generate": legacy_prompts.GENERATE,
                }.get(s.stage, legacy_prompts.DECISION_INSTRUCTIONS).encode()
            ).hexdigest(),
            usage=s.usage,
        )
        for sentence in result.sentences
        for s in sentence.stages
    ]
    return _empty(document, claims, runs)


async def infer_case(
    case: InferenceCase,
    *,
    arm,
    analysis_model,
    extraction_model,
    embedding_model,
    comparison_model,
    config=None,
    top_k=20,
    diagnostic_gold=None,
):
    """Run one benchmark pipeline arm without exposing gold labels to ordinary inference.

    Only the separate correct_evidence diagnostic accepts gold evidence. Results
    include predicted conflicts, retrieved spans, provider runs, and wall time.
    """
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    if diagnostic_gold is not None and arm != "correct_evidence":
        raise ValueError("Gold evidence is permitted only in the separate diagnostic")
    if arm == "correct_evidence" and diagnostic_gold is None:
        raise ValueError("Correct-evidence diagnostic requires gold evidence")
    start = time.perf_counter()
    query = await segment_document(
        prepare_document(case.markdown), backend="texttiling"
    )
    docs = [
        await segment_document(
            prepare_document(text, source=source), backend="texttiling"
        )
        for source, text in case.corpus.items()
    ]
    runs = []

    async def extract(doc):
        """Dispatch extraction for the selected arm and collect its model-run metadata."""
        if arm == "legacy":
            result = await _legacy(doc, analysis_model, extraction_model)
        elif arm == "one_pass":
            result = await extract_one_pass(doc, model=extraction_model, config=config)
        else:
            result = await extract_structured_claims(
                doc,
                analysis_model=analysis_model,
                extraction_model=extraction_model,
                config=config,
            )
        runs.extend(result.runs)
        return result

    if arm == "alignment":
        # Retrieve whole documents, then align source passages without edit labels.
        from .models import Section

        retrieval_docs = [
            d.model_copy(
                update={
                    "sections": [
                        Section(
                            id="s0",
                            start=0,
                            end=len(d.markdown),
                            text=d.markdown,
                            block_ids=[b.id for b in d.blocks],
                            boundary_reason="whole document",
                        )
                    ]
                }
            )
            for d in docs
            if d.markdown
        ]
        docs = retrieval_docs
        index = await build_evidence_index(
            docs, [_empty(d) for d in docs], embedding_model=embedding_model
        )
        runs.extend(index.runs)
        documents = await retrieve_evidence(
            query.markdown, index, top_k=top_k, mode="dense"
        )
        runs.extend(documents.runs)
        claims, candidates = [], {}
        from .models import Evidence

        for document in documents:
            other = docs[int(document.document_id[1:])]
            for section in query.sections:
                if section.kind in {"heading", "title", "metadata"}:
                    continue
                passages = other.blocks
                if not passages:
                    continue
                match = max(
                    passages,
                    key=lambda p: SequenceMatcher(
                        None, section.text, p.text, autojunk=False
                    ).ratio(),
                )
                if section.text == match.text:
                    continue
                claim = Assertion(
                    id=f"a{len(claims)}",
                    element_ids=[],
                    text=section.text,
                    predicate="source_statement",
                    arguments={"statement": section.text},
                    evidence=[
                        Span(start=section.start, end=section.end, text=section.text)
                    ],
                )
                claims.append(claim)
                candidates[claim.id] = [
                    Evidence(
                        id=f"{document.document_id}:{match.id}",
                        document_id=document.document_id,
                        kind="section",
                        text=match.text,
                        spans=[Span(start=match.start, end=match.end, text=match.text)],
                    )
                ]
    else:
        extraction = await extract(query)
        extractions = await ordered_map(
            extract, docs, max_concurrency=(config or Config()).max_concurrency
        )
        index = await build_evidence_index(
            docs, extractions, embedding_model=embedding_model
        )
        runs.extend(index.runs)
        if arm in {"legacy", "one_pass"}:
            # Both baselines retrieve only assertions using the same dense ranking.
            keep = [i for i, e in enumerate(index.evidence) if e.kind == "assertion"]
            index.evidence = [index.evidence[i] for i in keep]
            index.matrix = index.matrix[keep]
            index.term_counts = [index.term_counts[i] for i in keep]
        claims, candidates = extraction.assertions, {}
        for claim in claims:
            if arm == "correct_evidence":
                candidates[claim.id] = [
                    e
                    for e in index.evidence
                    if any(
                        docs[int(e.document_id[1:])].source == g.evidence_source
                        and any(_overlap(s, g.evidence_span) for s in e.spans)
                        for g in diagnostic_gold
                    )
                ]
            else:
                candidates[claim.id] = await retrieve_evidence(
                    claim.text,
                    index,
                    top_k=top_k,
                    mode="dense" if arm in {"legacy", "one_pass"} else "hybrid",
                )
                runs.extend(candidates[claim.id].runs)
    comparison = await compare_claims(
        claims,
        candidates,
        model=comparison_model,
        batch_size=1 if arm in {"legacy", "one_pass"} else 20,
        config=config,
    )
    runs.extend(comparison.runs)
    evidence = {e.id: e for items in candidates.values() for e in items}
    retrieved = {}
    for item in evidence.values():
        source = docs[int(item.document_id[1:])].source
        retrieved.setdefault(source, []).extend(item.spans)
    claims_by_id = {claim.id: claim for claim in claims}
    # Localization measures supplied pair provenance, not model-generated citations.
    predictions = [
        Prediction(
            evidence_source=docs[int(evidence[d.evidence_id].document_id[1:])].source,
            conflict_type=d.conflict_type,
            query_spans=claims_by_id[d.assertion_id].evidence,
            evidence_spans=evidence[d.evidence_id].spans,
        )
        for d in comparison.decisions
        if d.verdict == "conflict"
    ]
    predictions = list({p.model_dump_json(): p for p in predictions}.values())
    return ArmResult(
        case_id=case.id,
        arm=arm,
        predictions=predictions,
        retrieved=retrieved,
        runs=runs,
        latency_seconds=time.perf_counter() - start,
        missing_candidates=comparison.missing_candidates,
    )


def _overlap(a, b):
    """Return the character intersection length of two half-open spans."""
    return max(0, min(a.end, b.end) - max(a.start, b.start))


def score_results(cases, results):
    """Score predicted conflicts, types, retrieval coverage, localization, and resource usage."""
    lookup = {c.id: c for c in cases}
    tp = fp = fn = evidence_hits = gold_count = 0
    type_counts, localization = {}, []
    for result in results:
        gold = lookup[result.case_id].gold
        gold_count += len(gold)
        evidence_hits += sum(
            any(
                _overlap(g.evidence_span, s)
                for s in result.retrieved.get(g.evidence_source, [])
            )
            for g in gold
        )
        available = set(range(len(gold)))
        for prediction in result.predictions:
            matches = [
                i
                for i in available
                if gold[i].evidence_source == prediction.evidence_source
                and any(_overlap(s, gold[i].query_span) for s in prediction.query_spans)
                and any(
                    _overlap(s, gold[i].evidence_span)
                    for s in prediction.evidence_spans
                )
            ]
            counts = type_counts.setdefault(prediction.conflict_type, [0, 0, 0])
            if matches:
                i = max(
                    matches,
                    key=lambda i: sum(
                        _overlap(s, gold[i].query_span) for s in prediction.query_spans
                    ),
                )
                available.remove(i)
                tp += 1
                if prediction.conflict_type == gold[i].conflict_type:
                    counts[0] += 1
                else:
                    counts[1] += 1
                    type_counts.setdefault(gold[i].conflict_type, [0, 0, 0])[2] += 1

                def iou(spans, target):
                    """Compute character intersection-over-union between span coverage and a gold interval."""
                    covered = set().union(*(set(range(s.start, s.end)) for s in spans))
                    expected = set(range(target.start, target.end))
                    return len(covered & expected) / max(1, len(covered | expected))

                localization.append(
                    (
                        iou(prediction.query_spans, gold[i].query_span)
                        + iou(prediction.evidence_spans, gold[i].evidence_span)
                    )
                    / 2
                )
            else:
                fp += 1
                counts[1] += 1
        fn += len(available)
        for i in available:
            type_counts.setdefault(gold[i].conflict_type, [0, 0, 0])[2] += 1
    runs = [run for result in results for run in result.runs]
    return {
        "conflict_precision": tp / max(1, tp + fp),
        "conflict_recall": tp / max(1, tp + fn),
        "type_macro_f1": sum(
            2 * t / max(1, 2 * t + f + n) for t, f, n in type_counts.values()
        )
        / max(1, len(type_counts)),
        "evidence_recall": evidence_hits / max(1, gold_count),
        "localization_iou": sum(localization) / max(1, len(localization)),
        "model_calls": sum(r.usage.get("requests", 1) for r in runs),
        "input_tokens": sum(r.usage.get("input_tokens", 0) for r in runs),
        "output_tokens": sum(r.usage.get("output_tokens", 0) for r in runs),
        "latency_seconds": sum(r.latency_seconds for r in results),
        "missing_candidates": sum(len(r.missing_candidates) for r in results),
        "embedding_calls": sum(r.stage == "embedding" for r in runs),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


async def run_benchmark(cases, *, repeats=2, arms=ARMS, **models):
    """Repeat selected pipeline arms and aggregate metrics, split results, and prediction stability."""
    cases = list(cases)
    if repeats < 1 or len({c.id for c in cases}) != len(cases):
        raise ValueError("Require positive repeats and unique case IDs")
    report = {"split": family_split(cases), "arms": {}, "diagnostics": {}}
    for arm in arms:
        repetitions = []
        signatures = []
        for _ in range(repeats):
            results = []
            for case in cases:
                inference = InferenceCase(
                    id=case.id, markdown=case.markdown, corpus=case.corpus
                )
                result = await infer_case(
                    inference,
                    arm=arm,
                    **(
                        {"diagnostic_gold": case.gold}
                        if arm == "correct_evidence"
                        else {}
                    ),
                    **models,
                )
                results.append(result)
            repetitions.append(
                {
                    "metrics": score_results(cases, results),
                    "split_metrics": {
                        name: score_results(
                            cases, [r for r in results if r.case_id in ids]
                        )
                        for name, ids in report["split"].items()
                    },
                    "results": [r.model_dump(mode="json") for r in results],
                }
            )
            signatures.append(
                sorted(
                    (r.case_id, p.model_dump_json())
                    for r in results
                    for p in r.predictions
                )
            )
        destination = "diagnostics" if arm == "correct_evidence" else "arms"
        report[destination][arm] = {
            "repeats": repetitions,
            "exact_prediction_stability": sum(s == signatures[0] for s in signatures)
            / len(signatures),
            "cache_policy": "No application cache; provider caching is not controlled",
        }
    return report
