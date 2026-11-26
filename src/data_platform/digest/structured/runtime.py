"""Bounded typed model calls with one corrective retry and run provenance."""

import asyncio
import dataclasses
import hashlib
import json
import time
import uuid

from pydantic_ai import Agent, ModelRetry
from pydantic_ai.exceptions import UnexpectedModelBehavior

from .._events import emit
from .models import Config, RunMetadata
from .prompts import compose


class InputBudgetError(ValueError):
    """A complete typed request exceeds the configured conservative input budget."""

    pass


def encode_payload(payload):
    """Serialize Unicode payloads and Pydantic records to JSON for model requests."""
    return json.dumps(
        payload, ensure_ascii=False, default=lambda x: x.model_dump(mode="json")
    )


def check_budget(stage, payload, schema, config):
    """Reject requests exceeding the UTF-8 byte budget plus reserved retry overhead.

    Counts stage instructions, serialized payload, and output schema. It never
    truncates evidence and raises InputBudgetError when the estimate is too large.
    """
    text = (
        compose(stage)
        + encode_payload(payload)
        + encode_payload(schema.model_json_schema())
    )
    # UTF-8 byte count is a conservative token upper bound, requires no tokenizer
    # downloads/cache writes, and reserves space for a corrective response.
    count = len(text.encode("utf-8")) + 1024
    if count > config.max_input_tokens:
        raise InputBudgetError(
            f"{stage} requires at most {count} input tokens (conservative UTF-8 budget); budget is {config.max_input_tokens}. Reduce batch size/context or configure a larger model input budget. Input was not truncated."
        )


async def call(stage, payload, schema, model, config=None, validate=None):
    """Execute a budget-checked typed model stage with one corrective output retry.

    An optional validator may reject or replace the output. Returns the validated
    result and model usage/latency metadata; emits stage progress and propagates
    provider failures without fallback.
    """
    config = config or Config()
    check_budget(stage, payload, schema, config)
    prompt = compose(stage)
    agent = Agent(model, output_type=schema, instructions=prompt, retries={"output": 1})

    last_error = None
    call_id = uuid.uuid4().hex

    @agent.output_validator
    def check(output):
        """Apply the optional validator and convert invalid output into a corrective model retry."""
        nonlocal last_error
        if validate:
            try:
                replacement = validate(output)
                if replacement is not None:
                    output = replacement
            except (ValueError, KeyError) as exc:
                last_error = str(exc)
                emit(stage, status="retrying", call_id=call_id)
                raise ModelRetry(str(exc)) from exc
        return output

    start = time.perf_counter()
    emit(stage, status="running", call_id=call_id)
    try:
        result = await agent.run(encode_payload(payload))
    except UnexpectedModelBehavior as exc:
        emit(
            stage,
            status="failed",
            call_id=call_id,
            latency_seconds=time.perf_counter() - start,
        )
        raise UnexpectedModelBehavior(
            f"{stage} failed after output validation: {last_error or str(exc)}"
        ) from exc
    except asyncio.CancelledError:
        emit(
            stage,
            status="cancelled",
            call_id=call_id,
            latency_seconds=time.perf_counter() - start,
        )
        raise
    except Exception:
        emit(
            stage,
            status="failed",
            call_id=call_id,
            latency_seconds=time.perf_counter() - start,
        )
        raise
    emit(
        stage,
        status="completed",
        call_id=call_id,
        latency_seconds=time.perf_counter() - start,
    )
    return result.output, RunMetadata(
        stage=stage,
        model=result.response.model_name or str(model),
        prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),
        usage=dataclasses.asdict(result.usage),
        latency_seconds=time.perf_counter() - start,
    )


def validate_spans(spans, source, allowed=None, *, field="evidence"):
    """Require nonempty exact source spans within optional allowed evidence intervals."""
    if not spans:
        raise ValueError("Evidence spans are required")
    for span in spans:
        if (
            not 0 <= span.start < span.end <= len(source)
            or source[span.start : span.end] != span.text
        ):
            raise ValueError(
                f"{field}: span [{span.start}:{span.end}] does not match original source; supplied={span.text[:160]!r}, source_slice={source[span.start : span.end][:160]!r}. Copy a complete supplied source span exactly."
            )
        if allowed is not None and not any(
            a.start <= span.start < span.end <= a.end for a in allowed
        ):
            raise ValueError(
                f"{field}: span [{span.start}:{span.end}] is outside supplied target/context"
            )


def exact_ids(actual, expected):
    """Require complete expected ID coverage without duplicates or invented IDs."""
    if len(actual) != len(set(actual)) or set(actual) != set(expected):
        raise ValueError(f"Expected exactly these IDs: {list(expected)}; got {actual}")


def align_exact_spans(spans, source, allowed, *, field="evidence"):
    """Repair only uniquely located exact quotations inside supplied evidence."""
    aligned, repaired = [], False
    for span in spans:
        try:
            validate_spans([span], source, allowed, field=field)
            aligned.append(span)
            continue
        except ValueError:
            pass
        matches = set()
        if span.text:
            for context in allowed:
                cursor = context.start
                while cursor < context.end:
                    start = source.find(span.text, cursor, context.end)
                    if start < 0:
                        break
                    matches.add((start, start + len(span.text)))
                    cursor = start + 1
        if len(matches) != 1:
            raise ValueError(
                f"{field}: invalid span [{span.start}:{span.end}] for {span.text[:160]!r}; "
                f"found {len(matches)} exact matches in supplied evidence. "
                "Copy the intended complete target/context span with its provided offsets; do not paraphrase evidence."
            )
        start, end = next(iter(matches))
        aligned.append(span.model_copy(update={"start": start, "end": end}))
        repaired = True
    return aligned, repaired
