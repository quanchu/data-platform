"""Complete bounded comparison of explicit assertion/evidence candidate pairs."""

from collections.abc import Mapping
from typing import Literal

from pydantic import Field, create_model
from pydantic_ai.models.decision import DecisionModel

from .models import ComparisonResult, Config, Decisions, PairDecision, Record
from .runtime import InputBudgetError, call, check_budget, exact_ids

PairCategory = Literal[
    "no_conflict",
    "uncertain",
    "conflict_value",
    "conflict_date",
    "conflict_entity",
    "conflict_negation",
    "conflict_modality",
    "conflict_other",
]


def _decision_request(batch):
    """Build required enum questions with a local mapping to supplied pair IDs.

    Each ``pair_N`` field selects compatibility, uncertainty, or a conflict type.
    The provider generates neither IDs nor prose; the caller reconstructs compact
    decisions using the returned payload's ``questions`` mapping.
    """
    mapping = {
        f"pair_{i}": {"assertion_id": p["claim"].id, "evidence_id": p["evidence"].id}
        for i, p in enumerate(batch)
    }
    schema = create_model(
        "PairCategories",
        __base__=Record,
        **{
            key: (
                PairCategory,
                Field(
                    description=(
                        f"Classify pair {key}: assertion {ids['assertion_id']} versus evidence "
                        f"{ids['evidence_id']}. Choose no_conflict, uncertain, or the primary conflict type."
                    )
                ),
            )
            for key, ids in mapping.items()
        },
    )
    return {"pairs": batch, "questions": mapping}, schema


def equivalent(left, right):
    """Return whether resolved assertions have identical structured fact fields.

    Missing or unresolved assertions never qualify for the no-call shortcut.
    Text, IDs, and top-level evidence spans are not compared; values include
    their original text and normalization evidence.
    """
    if right is None or left.unresolved or right.unresolved:
        return False
    fields = {
        "predicate",
        "arguments",
        "values",
        "negated",
        "modality",
        "conditions",
        "attribution",
    }
    # Original values and normalization evidence are retained in this conservative test.
    return left.model_dump(include=fields) == right.model_dump(include=fields)


async def compare_claims(claims, evidence, *, model, batch_size=20, config=None):
    """Classify supplied claim/candidate pairs without generating citations.

    Args:
        claims: Iterable of structured assertions with unique IDs.
        evidence: Mapping from claim IDs to evidence candidates, or an iterable
            of candidates to compare against every claim.
        model: Provider model name or configured model instance. ``typesafe:``
            names and ``DecisionModel`` instances use fixed-choice questions;
            other models return compact decision objects directly.
        batch_size: Maximum pairs per call, from 1 to 20. Also capped by
            ``config.batch_size``. Batches run sequentially and shrink to fit
            the input budget; source context is never truncated.
        config: Optional input-budget and batch configuration.

    Returns:
        A ``ComparisonResult`` with pair IDs, verdicts, and conflict types,
        plus missing-candidate claim IDs and model-call usage/latency records.
        Verdicts are ``conflict``, ``no_conflict``, or ``uncertain``; only
        conflicts have a type. Exact structured matches bypass model calls.
        Claims without candidates receive no verdict. Shortcut decisions
        precede model decisions; output order need not match input pair order.

    Raises:
        ValueError: If batch size or input ID uniqueness is invalid.
        InputBudgetError: If a single pair exceeds the configured input budget.

    Provider errors and exhausted output-validation retries propagate to the
    caller without falling back to another model.
    """
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or not 1 <= batch_size <= 20
    ):
        raise ValueError("batch_size must be between 1 and 20")
    config = config or Config()
    typed_decisions = (
        isinstance(model, str) and model.startswith("typesafe:")
    ) or isinstance(model, DecisionModel)
    stage = "compare_decisions" if typed_decisions else "compare"
    claims = list(claims)
    exact_ids([c.id for c in claims], {c.id for c in claims})
    if not isinstance(evidence, Mapping):
        items = list(evidence)
        evidence = {c.id: items for c in claims}
    decisions, missing, pairs, runs = [], [], [], []
    for claim in claims:
        candidates = list(evidence.get(claim.id, []))
        exact_ids([e.id for e in candidates], {e.id for e in candidates})
        if not candidates:
            missing.append(claim.id)
        for item in candidates:
            if equivalent(claim, item.assertion):
                decisions.append(
                    PairDecision(
                        assertion_id=claim.id,
                        evidence_id=item.id,
                        verdict="no_conflict",
                        conflict_type=None,
                    )
                )
            else:
                pairs.append({"claim": claim, "evidence": item})
    cursor = 0
    while cursor < len(pairs):
        batch = pairs[cursor : cursor + min(batch_size, config.batch_size)]
        while True:
            payload, schema = (
                _decision_request(batch)
                if typed_decisions
                else ({"pairs": batch}, Decisions)
            )
            try:
                check_budget(stage, payload, schema, config)
                break
            except InputBudgetError:
                if len(batch) == 1:
                    raise
                batch = batch[: max(1, len(batch) // 2)]
        lookup = {(p["claim"].id, p["evidence"].id): p for p in batch}

        def validate(output, lookup=lookup):
            """Require complete pair coverage and consistent verdict/type values."""
            exact_ids(
                [(d.assertion_id, d.evidence_id) for d in output.decisions], lookup
            )
            for decision in output.decisions:
                if (decision.verdict == "conflict") != bool(decision.conflict_type):
                    raise ValueError("Only conflicts require a conflict type")

        output, run = await call(
            stage, payload, schema, model, config, None if typed_decisions else validate
        )
        if typed_decisions:
            for key, ids in payload["questions"].items():
                category = getattr(output, key)
                is_conflict = category.startswith("conflict_")
                decisions.append(
                    PairDecision(
                        **ids,
                        verdict="conflict" if is_conflict else category,
                        conflict_type=category.removeprefix("conflict_")
                        if is_conflict
                        else None,
                    )
                )
        else:
            decisions.extend(output.decisions)
        runs.append(run)
        cursor += len(batch)
    return ComparisonResult(decisions=decisions, missing_candidates=missing, runs=runs)
