"""Lossless preparation, shared block segmentation and reviewable headings."""

import dataclasses
from itertools import pairwise

from .._events import observe
from .._text.markdown import list_spans, parse_blocks
from .._text.quotations import quotation_spans
from ..segmenter.texttiling.document_structure import parse_document_structure
from ..segmenter.texttiling.texttiling_segmenter import _topic_boundaries
from .models import (
    Block,
    BoundaryPlan,
    Config,
    HeadingPlan,
    PreparedDocument,
    Section,
    Span,
)
from .runtime import call, exact_ids, validate_spans

STRUCTURAL = {"title", "heading", "metadata", "quote"}


def prepare_document(markdown: str, *, source=None) -> PreparedDocument:
    """Parse Markdown into lossless blocks and initial sections without model calls."""
    return _prepare_document(markdown, source, parse_document_structure(markdown))


def _prepare_document(markdown, source, structure):
    """Combine parsed structure, protected containers, and quotations into a source partition."""
    parsed = parse_blocks(markdown, tables=True)
    protected = [
        (b.start, b.end, b.kind)
        for b in parsed
        if b.kind not in {"paragraph", "heading", "blockquote"}
    ]
    for a, b in list_spans(markdown):
        protected = [(x, y, k) for x, y, k in protected if not (a <= x and y <= b)]
        protected.append((a, b, "list"))
    quotes = [
        (q.start, q.end, "quote")
        for q in quotation_spans(markdown)
        if not any(a < q.end and q.start < b for a, b, _ in protected)
    ]
    special = (
        protected
        + quotes
        + [(b.start, b.end, b.kind) for b in structure.blocks if b.kind != "list"]
    )
    cuts = {0, len(markdown)}
    cuts.update(p for b in parsed for p in (b.start, b.end))
    cuts.update(p for a, b, _ in special for p in (a, b))
    cuts = sorted(p for p in cuts if not any(a < p < b for a, b, _ in special))
    spans = []
    for a, b in pairwise(cuts):
        if not markdown[a:b].strip() and spans:
            x, _, k = spans[-1]
            spans[-1] = (x, b, k)
        elif a != b:
            kind = next((k for x, y, k in special if x <= a and b <= y), "prose")
            spans.append((a, b, kind))
    blocks = [
        Block(id=f"b{i}", start=a, end=b, kind=k, text=markdown[a:b])
        for i, (a, b, k) in enumerate(spans)
    ]
    metadata = [
        Span(start=b.start, end=b.end, text=markdown[b.start : b.end])
        for b in structure.blocks
        if b.kind == "metadata"
    ]
    return PreparedDocument(
        markdown=markdown,
        source=source,
        blocks=blocks,
        publication_metadata=metadata,
        diagnostics=[
            {
                "stage": "heading_detection",
                "candidates": [dataclasses.asdict(c) for c in structure.candidates],
            }
        ]
        if structure.candidates
        else [],
        sections=_inherit_source_headings(
            [_section([b], f"s{i}", "source block") for i, b in enumerate(blocks)]
        ),
    )


def _section(blocks, id, reason):
    """Combine a nonempty ordered block sequence into one source-aligned section."""
    first, last = blocks[0], blocks[-1]
    return Section(
        id=id,
        start=first.start,
        end=last.end,
        text="".join(b.text for b in blocks),
        block_ids=[b.id for b in blocks],
        kind=first.kind if len(blocks) == 1 else "prose",
        boundary_reason=reason,
    )


def _inherit_source_headings(sections):
    """Attach each source heading to its next eligible content section."""
    result, heading = [], None
    for section in sections:
        if section.kind == "heading":
            heading = Span(start=section.start, end=section.end, text=section.text)
        elif (
            section.kind not in {"title", "metadata"}
            and section.text.strip()
            and heading is not None
        ):
            section = section.model_copy(update={"source_heading": heading})
            heading = None
        result.append(section)
    return result


def _validate_plan(plan, blocks):
    """Require ordered complete block coverage and isolation of structural blocks."""
    flat = [id for group in plan.groups for id in group.block_ids]
    if flat != [b.id for b in blocks]:
        raise ValueError("Groups must cover every block exactly once in source order")
    lookup = {b.id: b for b in blocks}
    for group in plan.groups:
        if not group.block_ids:
            raise ValueError("Groups cannot be empty")
        if len(group.block_ids) > 1 and any(
            lookup[id].kind in STRUCTURAL for id in group.block_ids
        ):
            raise ValueError(
                "Quotation and structural blocks must have their own section"
            )


async def segment_document(
    document, *, backend, model=None, config=None, heading_model=None
):
    """Group prepared blocks with TextTiling or an LLM while preserving source boundaries.

    Optional heading_model classifies plain source heading candidates first.
    Returns a new document with segmentation provenance and model runs.
    """
    config = config or Config()
    if backend not in {"llm", "texttiling"}:
        raise ValueError("backend must be llm or texttiling")
    classifier = heading_model or (model if backend == "llm" else None)
    if classifier is not None:
        from pydantic import StrictBool

        from ..segmenter.texttiling.document_structure import confirm_candidates
        from .models import Record

        class Decisions(Record):
            """Ordered boolean decisions for plain-text source heading candidates."""

            decisions: list[StrictBool]

        structure = parse_document_structure(document.markdown)
        decisions, runs = [], list(document.runs)
        for offset in range(0, len(structure.candidates), config.batch_size):
            candidates = structure.candidates[offset : offset + config.batch_size]

            count = len(candidates)

            def validate(out, count=count):
                """Validate complete heading-candidate decisions for the current batch."""
                if len(out.decisions) != count:
                    raise ValueError("Return one decision per candidate")

            result, run = await call(
                "detect_headings",
                {"candidates": [dataclasses.asdict(c) for c in candidates]},
                Decisions,
                classifier,
                config,
                validate,
            )
            decisions.extend(result.decisions)
            runs.append(run)
        confirmed = confirm_candidates(structure, decisions)
        classified = _prepare_document(document.markdown, document.source, confirmed)
        document = classified.model_copy(
            update={
                "runs": runs,
                "diagnostics": [
                    {
                        "stage": "heading_detection",
                        "candidates": [
                            dataclasses.asdict(c) for c in confirmed.candidates
                        ],
                    }
                ],
            }
        )
    blocks = document.blocks
    if not blocks:
        return document.model_copy(deep=True)
    runs, diagnostics = list(document.runs), list(document.diagnostics)
    if backend == "llm":
        if model is None:
            raise ValueError("The llm backend requires a model")
        plan, run = await call(
            "segment",
            {"blocks": blocks},
            BoundaryPlan,
            model,
            config,
            lambda p: _validate_plan(p, blocks),
        )
        lookup = {b.id: b for b in blocks}
        groups = [([lookup[id] for id in g.block_ids], g.reason) for g in plan.groups]
        runs.append(run)
    else:
        groups = []
        pending = []

        def flush():
            """Emit topic-based groups for accumulated prose blocks and clear the pending buffer."""
            if not pending:
                return
            # Mask code while preserving character offsets and reuse legacy scoring.
            masked = list(document.markdown)
            for b in pending:
                if b.kind in {"fence", "code_block"}:
                    masked[b.start : b.end] = " " * (b.end - b.start)

            def capture(event):
                """Collect TextTiling gap-score events as document diagnostics."""
                if event["stage"] == "gap_scores":
                    diagnostics.append(event["data"])

            with observe(capture):
                boundaries = _topic_boundaries(
                    "".join(masked), [(b.start, b.end) for b in pending]
                )
            for a, b in pairwise([0, *boundaries, len(pending)]):
                groups.append((pending[a:b], "topic depth" if a else "source boundary"))
            pending.clear()

        for block in blocks:
            if block.kind in STRUCTURAL:
                flush()
                groups.append(([block], block.kind))
            else:
                pending.append(block)
        flush()
    sections = [
        _section(group, f"s{i}", reason) for i, (group, reason) in enumerate(groups)
    ]
    return document.model_copy(
        deep=True,
        update={
            "sections": _inherit_source_headings(sections),
            "runs": runs,
            "diagnostics": diagnostics,
        },
    )


def render_heading(frame, language="en"):
    """Render a supported factual heading in the selected language, or return None for review."""
    if (
        frame.review_reason
        or frame.modality == "unsupported"
        or not all((frame.subject, frame.predicate, frame.object_value))
    ):
        return None
    if any(
        "\n" in field or "\r" in field
        for field in (
            frame.subject,
            frame.predicate,
            frame.object_value,
            frame.time_scope,
            frame.attribution,
        )
    ):
        return None
    modal = {
        "en": {"asserted": "", "possible": "may ", "required": "must "},
        "vi": {"asserted": "", "possible": "có thể ", "required": "phải "},
    }[language][frame.modality]
    negation = (
        (("not " if modal else "does not ") if language == "en" else "không ")
        if frame.negated
        else ""
    )
    text = f"{frame.subject} {modal}{negation}{frame.predicate} {frame.object_value}"
    if frame.time_scope:
        text += f" ({frame.time_scope})"
    if frame.attribution:
        text += (
            f" — {'according to' if language == 'en' else 'theo'} {frame.attribution}"
        )
    return text


async def generate_document_headings(document, *, model, config=None):
    """Generate grounded heading frames for content without source headings and retain review flags."""
    config = config or Config()
    targets = [
        s
        for s in document.sections
        if s.kind not in {"title", "heading", "metadata"} and s.source_heading is None
    ]
    frames, runs = {}, list(document.runs)
    for offset in range(0, len(targets), config.batch_size):
        batch = targets[offset : offset + config.batch_size]

        def validate(plan, batch=batch):
            """Require one frame per target section and original evidence for accepted headings."""
            exact_ids([f.section_id for f in plan.frames], [s.id for s in batch])
            for frame in plan.frames:
                section = next(s for s in batch if s.id == frame.section_id)
                if not frame.review_reason:
                    validate_spans(frame.evidence, document.markdown, [section])

        plan, run = await call(
            "headings",
            {
                "sections": batch,
                "language": config.language,
                "publication_metadata": document.publication_metadata,
            },
            HeadingPlan,
            model,
            config,
            validate,
        )
        runs.append(run)
        frames.update((f.section_id, f) for f in plan.frames)
    sections = []
    for section in document.sections:
        if section.id in frames:
            frame = frames[section.id]
            heading = render_heading(frame, config.language)
            section = section.model_copy(
                update={
                    "frame": frame,
                    "heading": heading,
                    "review_flags": [
                        frame.review_reason or "Unsupported heading construction"
                    ]
                    if heading is None
                    else [],
                }
            )
        sections.append(section)
    return document.model_copy(deep=True, update={"sections": sections, "runs": runs})


def render_document(document, *, format_source_headings=False) -> str:
    """Render annotated Markdown while retaining original text and optionally formatting source headings."""
    rendered, cursor = [], 0
    for section in document.sections:
        rendered.append(document.markdown[cursor : section.start])
        if format_source_headings and section.kind in {"title", "heading"}:
            original = document.markdown[section.start : section.end]
            if not original.lstrip().startswith("#") and not any(
                line.strip() and set(line.strip()) <= {"=", "-"}
                for line in original.splitlines()[1:]
            ):
                rendered.append("# " if section.kind == "title" else "## ")
        if section.heading:
            rendered.append(f"## {section.heading}\n\n")
        rendered.append(document.markdown[section.start : section.end])
        cursor = section.end
    rendered.append(document.markdown[cursor:])
    return "".join(rendered)
