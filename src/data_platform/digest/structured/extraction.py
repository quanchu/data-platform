"""Two bounded passes over target units, always grounded in original evidence."""

import datetime
import re
from decimal import Decimal, InvalidOperation
from typing import Literal

from pydantic import Field, create_model

from .._text.markdown import parse_blocks
from .._text.sentences import sentence_spans
from .models import (
    Assertion,
    Assertions,
    Audit,
    Config,
    Element,
    Exclusion,
    Selection,
    Span,
    StructuredExtractionResult,
    Target,
)
from .runtime import (
    InputBudgetError,
    align_exact_spans,
    call,
    check_budget,
    encode_payload,
    exact_ids,
    validate_spans,
)


def extraction_targets(document):
    """Build sentence and table-row targets with original context and unsupported-block exclusions."""
    targets, unsupported = [], []

    def add(a, b, block, kind, context):
        """Append a source-aligned target with a deterministic document-local ID."""
        section = next(s for s in document.sections if s.start <= a < s.end)
        targets.append(
            Target(
                id=f"t{len(targets)}",
                start=a,
                end=b,
                text=document.markdown[a:b],
                kind=kind,
                section_id=section.id,
                context=context,
            )
        )

    for block in document.blocks:
        section_index = next(
            i for i, s in enumerate(document.sections) if s.start <= block.start < s.end
        )
        neighbors = list(
            document.sections[max(0, section_index - 1) : section_index + 2]
        )
        # Structural heading/metadata sections must not hide the adjacent prose.
        for direction in (-1, 1):
            i = section_index + direction
            while 0 <= i < len(document.sections):
                section = document.sections[i]
                if section not in neighbors:
                    neighbors.append(section)
                if section.kind not in {"title", "heading", "metadata"}:
                    break
                i += direction
        context = [Span(start=s.start, end=s.end, text=s.text) for s in neighbors]
        context += document.publication_metadata
        if block.kind in {"title", "heading", "metadata"}:
            continue
        if block.kind == "table":
            table = next(
                b
                for b in parse_blocks(document.markdown, tables=True)
                if b.start == block.start
            )
            headers = [
                Span(start=c.start, end=c.end, text=document.markdown[c.start : c.end])
                for c in table.children
                if c.kind == "thead"
            ]
            for body in table.children:
                if body.kind == "tbody":
                    for row in body.children:
                        add(row.start, row.end, block, "table_row", context + headers)
        elif block.kind in {"prose", "quote"}:
            for a, b in sentence_spans(document.markdown, block.start, block.end):
                add(a, b, block, "sentence", context)
        else:
            unsupported.append(
                Exclusion(
                    id=block.id, reason=f"Unsupported extraction content: {block.kind}"
                )
            )
    return targets, unsupported


def _payload(document, batch):
    """Build a batch request with deduplicated context and non-evidentiary section labels."""
    context = {(s.start, s.end): s for t in batch for s in t.context}
    return {
        "source": document.source,
        "publication_metadata": document.publication_metadata,
        "targets": [t.model_dump(exclude={"context"}) for t in batch],
        "context_only": list(context.values()),
        "section_labels": [
            {
                "section_id": s.id,
                "heading": s.heading,
                "source_heading": s.source_heading,
            }
            for s in document.sections
            if s.id in {t.section_id for t in batch}
        ],
    }


def _allowed(batch):
    """Collect target and contextual spans allowed as evidence for a batch."""
    return [s for t in batch for s in [t, *t.context]]


def validate_selection(selection, batch, source):
    """Validate unique elements, complete target accounting, and source-grounded evidence."""
    ids = [e.id for e in selection.elements]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate element IDs")
    selected = {e.target_id for e in selection.elements}
    excluded = [e.id for e in selection.excluded_targets]
    exact_ids([*selected, *excluded], [t.id for t in batch])
    targets = {t.id: t for t in batch}
    for element in selection.elements:
        validate_spans(element.evidence, source, _allowed(batch))
        target = targets[element.target_id]
        if not any(
            e.start < target.end and target.start < e.end for e in element.evidence
        ):
            raise ValueError("Selected element needs evidence overlapping its target")


_NUMBER = re.compile(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?")
_SCALES = {"hundred": 100, "thousand": 1000, "million": 1000000, "billion": 1000000000}
_WORD_NUMBERS = {
    word: i
    for i, word in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
            "twenty",
        ]
    )
}


def _number_value(original, unit=None):
    """Parse a bounded set of exact quantities; never strip inequality qualifiers."""
    text = original.strip().casefold()
    scale = None
    for suffix in _SCALES:
        if text.endswith(" " + suffix):
            text = text[: -len(suffix)].strip()
            scale = suffix
            break
    if _NUMBER.fullmatch(text):
        number = Decimal(text.replace(",", ""))
    elif text in _WORD_NUMBERS:
        number = Decimal(_WORD_NUMBERS[text])
    else:
        return None
    # Keep the mantissa when the named unit itself explicitly carries the scale.
    if scale and not re.search(r"\b" + scale + r"\b", (unit or "").casefold()):
        number *= _SCALES[scale]
    return number


def _conservative_numbers(output):
    """Clear unsupported numeric normalizations while retaining originals and review notes."""
    assertions = []
    for assertion in output.assertions:
        values = []
        for value in assertion.values:
            if (
                value.kind == "number"
                and value.normalized is not None
                and _number_value(value.original, value.unit) is None
            ):
                value = value.model_copy(
                    update={
                        "normalized": None,
                        "normalization_note": "Numeric expression is unsupported or ambiguous; original retained without normalization.",
                    }
                )
            values.append(value)
        assertions.append(assertion.model_copy(update={"values": values}))
    return output.model_copy(update={"assertions": assertions})


def validate_assertions(output, selection, batch, source):
    """Validate element accounting, source evidence, qualifications, and conservative normalization.

    Returns a validated copy after permitted exact-span alignment and numeric
    normalization repairs. Missing, invented, or unsupported references raise
    ValueError rather than silently dropping claims.
    """
    output = _conservative_numbers(output)
    aligned_assertions = []
    for assertion in output.assertions:
        values = []
        for index, value in enumerate(assertion.values):
            if value.normalization_evidence:
                spans, repaired = align_exact_spans(
                    value.normalization_evidence,
                    source,
                    _allowed(batch),
                    field=f"assertion {assertion.id}, values[{index}].normalization_evidence",
                )
                if repaired:
                    note = "Normalization evidence offsets repaired using a unique exact source match."
                    value = value.model_copy(
                        update={
                            "normalization_evidence": spans,
                            "normalization_note": " ".join(
                                filter(None, [value.normalization_note, note])
                            ),
                        }
                    )
            values.append(value)
        aligned_assertions.append(assertion.model_copy(update={"values": values}))
    output = output.model_copy(update={"assertions": aligned_assertions})
    elements = {e.id: e for e in selection.elements}
    retained = {id for a in output.assertions for id in a.element_ids}
    exact_ids([*retained, *(e.id for e in output.excluded_elements)], elements)
    exact_ids([a.id for a in output.assertions], {a.id for a in output.assertions})
    signatures = set()
    for assertion in output.assertions:
        if not assertion.element_ids or len(set(assertion.element_ids)) != len(
            assertion.element_ids
        ):
            raise ValueError("Assertion needs unique element references")
        validate_spans(assertion.evidence, source, _allowed(batch))
        if (
            any(elements[id].unresolved for id in assertion.element_ids)
            and not assertion.unresolved
        ):
            raise ValueError("Unresolved references must stay unresolved")
        for id in assertion.element_ids:
            if not any(
                e.start < s.end and s.start < e.end
                for e in assertion.evidence
                for s in elements[id].evidence
            ):
                raise ValueError(
                    "Assertion evidence must support every referenced element"
                )
        signature = encode_payload(
            assertion.model_dump(exclude={"id", "element_ids", "evidence"})
        )
        if signature in signatures:
            raise ValueError("Duplicate assertions")
        signatures.add(signature)
        evidence_text = " ".join(s.text for s in assertion.evidence)
        for value in assertion.values:
            if not value.original or value.original not in evidence_text:
                raise ValueError("Original value must occur in evidence")
            if value.normalization_evidence:
                validate_spans(
                    value.normalization_evidence,
                    source,
                    _allowed(batch),
                    field=f"assertion {assertion.id}, normalization_evidence",
                )
            if value.normalized is None:
                continue
            if value.kind == "number":
                try:
                    original = _number_value(value.original, value.unit)
                    normalized = Decimal(value.normalized)
                    if (
                        not original.is_finite()
                        or not normalized.is_finite()
                        or original != normalized
                    ):
                        raise ValueError(
                            f"Assertion {assertion.id}: numeric normalization changes value: original={value.original!r}, normalized={value.normalized!r}, unit={value.unit!r}"
                        )
                except InvalidOperation as exc:
                    raise ValueError(
                        f"Assertion {assertion.id}: invalid numeric normalization {value.normalized!r} for {value.original!r}; retain null"
                    ) from exc
            elif value.kind == "date":
                try:
                    # Validate the calendar without inventing precision in the
                    # returned value: a reporting year is not January 1.
                    if re.fullmatch(r"[0-9]{4}", value.normalized):
                        datetime.date(int(value.normalized), 1, 1)
                    elif re.fullmatch(r"[0-9]{4}-[0-9]{2}", value.normalized):
                        datetime.date.fromisoformat(value.normalized + "-01")
                    elif re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value.normalized):
                        datetime.date.fromisoformat(value.normalized)
                    else:
                        raise ValueError("Unsupported date format")
                except ValueError as exc:
                    raise ValueError(
                        "Normalized date must be valid YYYY, YYYY-MM, or YYYY-MM-DD; "
                        "preserve source precision or retain null"
                    ) from exc
                if value.normalized != value.original:
                    parsed = None
                    for fmt in (
                        "%B %d, %Y",
                        "%b %d, %Y",
                        "%d %B %Y",
                        "%d %b %Y",
                        "%Y/%m/%d",
                    ):
                        try:
                            parsed = (
                                datetime.datetime.strptime(value.original, fmt)
                                .date()
                                .isoformat()
                            )
                            break
                        except ValueError:
                            pass
                    if parsed != value.normalized:
                        raise ValueError(
                            "Date normalization is ambiguous or changes value; retain null"
                        )
            elif (
                value.normalized != value.original and not value.normalization_evidence
            ):
                raise ValueError("Text normalization requires evidence")

    return output


def _assertion_schema(element_ids):
    """Constrain model-generated references to this batch's selected IDs."""
    reference = Literal[tuple(element_ids)]
    assertion = create_model(
        "SelectedAssertion",
        __base__=Assertion,
        element_ids=(list[reference], Field(min_length=1)),
    )
    exclusion = create_model(
        "SelectedExclusion", __base__=Exclusion, id=(reference, ...)
    )
    return create_model(
        "SelectedAssertions",
        __base__=Assertions,
        assertions=(list[assertion], ...),
        excluded_elements=(list[exclusion], ...),
    )


async def extract_structured_claims(
    document,
    *,
    analysis_model,
    extraction_model,
    audit=False,
    config=None,
    audit_model=None,
    audit_explanation_model=None,
):
    """Select factual elements, generate structured assertions, and optionally audit them.

    analysis_model selects facts and extraction_model generates assertions. With
    no audit model settings, audit=True uses the analysis model for legacy prose
    audits. Explicit audit settings enable fixed-choice decisions and optional
    flagged-only explanations. audit=False skips all audit calls. Input budgets
    split batches without truncating source evidence; no files are written.
    """
    return await _extract(
        document,
        analysis_model=analysis_model,
        extraction_model=extraction_model,
        audit=audit,
        audit_model=audit_model,
        audit_explanation_model=audit_explanation_model,
        config=config,
        one_pass=False,
    )


async def extract_one_pass(document, *, model, config=None):
    """Ablation API used by the comparative benchmark."""
    return await _extract(
        document,
        analysis_model=model,
        extraction_model=model,
        config=config,
        one_pass=True,
    )


async def _extract(
    document,
    *,
    analysis_model,
    extraction_model,
    config=None,
    audit=False,
    audit_model=None,
    audit_explanation_model=None,
    one_pass=False,
):
    """Run bounded selection/extraction batches, assign stable IDs, and collect optional audits."""
    config = config or Config()
    targets, unsupported = extraction_targets(document)
    selections, assertions, exclusions, runs, audits = [], [], [], [], []
    cursor = 0
    while cursor < len(targets):
        batch = targets[cursor : cursor + config.batch_size]
        stage = "one_pass" if one_pass else "select"
        while True:
            payload = _payload(document, batch)
            try:
                check_budget(
                    stage, payload, Assertions if one_pass else Selection, config
                )
                break
            except InputBudgetError:
                if len(batch) == 1:
                    raise
                batch = batch[: max(1, len(batch) // 2)]
        if one_pass:
            selection = Selection(
                elements=[
                    Element(
                        id=t.id,
                        target_id=t.id,
                        text=t.text,
                        evidence=[Span(start=t.start, end=t.end, text=t.text)],
                    )
                    for t in batch
                ],
                excluded_targets=[],
            )
        else:
            selection, run = await call(
                "select",
                payload,
                Selection,
                analysis_model,
                config,
                lambda out, batch=batch: validate_selection(
                    out, batch, document.markdown
                ),
            )
            runs.append(run)

        async def extract_batch(units, selected):
            """Extract selected elements with bounded IDs, splitting oversized requests recursively."""
            if not selected.elements:
                return Assertions(assertions=[], excluded_elements=[])
            request = _payload(document, units)
            schema = Assertions
            if not one_pass:
                # Target exclusions were already accounted for during selection.
                # Do not ask extraction to re-emit them as element exclusions.
                request["selection"] = {"elements": selected.elements}
                request["allowed_element_ids"] = [e.id for e in selected.elements]
                schema = _assertion_schema(request["allowed_element_ids"])
            try:
                check_budget(
                    "one_pass" if one_pass else "extract", request, schema, config
                )
            except InputBudgetError:
                if len(units) == 1:
                    raise
                outputs = []
                for subset in (units[: len(units) // 2], units[len(units) // 2 :]):
                    ids = {t.id for t in subset}
                    partial = Selection(
                        elements=[e for e in selected.elements if e.target_id in ids],
                        excluded_targets=[
                            e for e in selected.excluded_targets if e.id in ids
                        ],
                    )
                    outputs.append(await extract_batch(subset, partial))
                return Assertions(
                    assertions=[
                        a.model_copy(update={"id": f"part{i}_{j}"})
                        for i, o in enumerate(outputs)
                        for j, a in enumerate(o.assertions)
                    ],
                    excluded_elements=[e for o in outputs for e in o.excluded_elements],
                )
            output, run = await call(
                "one_pass" if one_pass else "extract",
                request,
                schema,
                extraction_model,
                config,
                lambda out: validate_assertions(
                    out, selected, units, document.markdown
                ),
            )
            runs.append(run)
            return Assertions.model_validate(output.model_dump())

        output = await extract_batch(batch, selection)
        # Model-local element and assertion IDs become deterministic document-local IDs.
        mapping = {
            e.id: f"e{len(selections)}_{i}" for i, e in enumerate(selection.elements)
        }
        selection = selection.model_copy(
            update={
                "elements": [
                    e.model_copy(update={"id": mapping[e.id]})
                    for e in selection.elements
                ]
            }
        )
        fresh = [
            a.model_copy(
                update={
                    "id": f"a{len(assertions) + i}",
                    "element_ids": [mapping[id] for id in a.element_ids],
                }
            )
            for i, a in enumerate(output.assertions)
        ]
        selections.append(selection)
        assertions.extend(fresh)
        exclusions.extend(
            e.model_copy(update={"id": mapping[e.id]}) for e in output.excluded_elements
        )
        if (
            audit
            and fresh
            and (audit_model is not None or audit_explanation_model is not None)
        ):
            from .audit import audit_assertions

            items, audit_runs = await audit_assertions(
                fresh,
                payload,
                audit_model if audit_model is not None else analysis_model,
                audit_explanation_model,
                config,
            )
            audits.extend(items)
            runs.extend(audit_runs)
        elif audit and fresh:

            async def audit_batch(items, payload=payload):
                """Run the legacy prose audit with complete ID coverage and recursive budget splitting."""
                try:
                    check_budget(
                        "audit", {**payload, "assertions": items}, Audit, config
                    )
                except InputBudgetError:
                    if len(items) == 1:
                        raise
                    await audit_batch(items[: len(items) // 2])
                    await audit_batch(items[len(items) // 2 :])
                    return
                result, run = await call(
                    "audit",
                    {**payload, "assertions": items},
                    Audit,
                    analysis_model,
                    config,
                    lambda out: exact_ids(
                        [i.assertion_id for i in out.items], [a.id for a in items]
                    ),
                )
                audits.extend(result.items)
                runs.append(run)

            await audit_batch(fresh)
        cursor += len(batch)
    return StructuredExtractionResult(
        document=document,
        targets=targets,
        selections=selections,
        assertions=assertions,
        excluded_elements=exclusions,
        unsupported=unsupported,
        runs=runs,
        audits=audits,
    )
