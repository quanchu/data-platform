"""Fixed-choice audit decisions and optional, flagged-only prose explanations."""

from pydantic import Field, create_model

from .models import AuditCategory, AuditExplanations, AuditItem, Record
from .runtime import InputBudgetError, call, check_budget, exact_ids


def decision_schema(assertions):
    # IDs remain local metadata; the provider only selects enum values.
    """Build fixed-choice audit fields and their deterministic mapping to assertion IDs."""
    mapping = {f"claim_{i}": a.id for i, a in enumerate(assertions)}
    schema = create_model(
        "AuditDecisions",
        __base__=Record,
        **{
            field: (
                AuditCategory,
                Field(description=f"Primary audit category for assertion {id}."),
            )
            for field, id in mapping.items()
        },
    )
    return schema, mapping


async def audit_assertions(assertions, context, model, explanation_model, config):
    """Audit assertions in bounded batches and optionally explain only flagged decisions.

    Returns audit items and separate decision/explanation run records without
    modifying assertions. Uncertain decisions require review. Oversized single
    items and provider failures propagate without fallback.
    """
    audits, runs = [], []

    async def decide(items):
        """Split an over-budget batch or collect one fixed-choice decision per assertion."""
        schema, mapping = decision_schema(items)
        payload = {**context, "assertions": items, "questions": mapping}
        try:
            check_budget("audit_decisions", payload, schema, config)
        except InputBudgetError:
            if len(items) == 1:
                raise
            await decide(items[: len(items) // 2])
            await decide(items[len(items) // 2 :])
            return
        output, run = await call("audit_decisions", payload, schema, model, config)
        runs.append(run)
        for field, id in mapping.items():
            category = getattr(output, field)
            audits.append(
                AuditItem(
                    assertion_id=id,
                    supported=category == "supported",
                    issue_category=category,
                    reason=""
                    if category == "supported"
                    else (
                        "Requires review; evidence is uncertain."
                        if category == "uncertain"
                        else category.replace("_", " ").capitalize() + "."
                    ),
                )
            )

    by_id = {a.id: a for a in assertions}
    explanations = {}

    async def explain(items):
        """Explain flagged IDs in budget-bounded batches without changing their decisions."""
        payload = {
            **context,
            "assertions": [by_id[a.assertion_id] for a in items],
            "decisions": items,
        }
        try:
            check_budget("audit_explanations", payload, AuditExplanations, config)
        except InputBudgetError:
            if len(items) == 1:
                raise
            await explain(items[: len(items) // 2])
            await explain(items[len(items) // 2 :])
            return
        output, run = await call(
            "audit_explanations",
            payload,
            AuditExplanations,
            explanation_model,
            config,
            lambda out: exact_ids(
                [i.assertion_id for i in out.items], [i.assertion_id for i in items]
            ),
        )
        runs.append(run)
        explanations.update({i.assertion_id: i.reason for i in output.items})

    for start in range(0, len(assertions), config.batch_size):
        await decide(assertions[start : start + config.batch_size])
    flagged = [a for a in audits if not a.supported]
    if explanation_model is not None:
        for start in range(0, len(flagged), config.batch_size):
            await explain(flagged[start : start + config.batch_size])
    return [
        a.model_copy(update={"reason": explanations[a.assertion_id]})
        if a.assertion_id in explanations
        else a
        for a in audits
    ], runs
