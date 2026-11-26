"""Source provenance and strict model output contracts."""

from typing import Any, Literal

from pydantic import Field

from ..source import Document, Record, Section, Sentence, Span, Text


class Rewrite(Record):
    """Generated replacement text for filtering or clarification."""

    text: Text


class GeneratedClaims(Record):
    """Standalone factual claim texts generated from a clarified sentence."""

    claims: list[Text]


class Claim(Span):
    """Standalone claim text linked to its original sentence offsets and indices."""

    text: str
    section_index: int
    sentence_index: int


class StageRecord(Record):
    """Typed stage output with provider identity, confidence, and usage metadata."""

    stage: str
    output: dict[str, Any]
    model: str | None = None
    confidence: Any = None
    usage: dict[str, Any] = Field(default_factory=dict)


class SentenceResult(Sentence):
    """Source sentence and its selected text, clarification, claims, and processing status."""

    selected_text: str | None = None
    clarified_text: str | None = None
    claims: list[Claim] = Field(default_factory=list)
    stages: list[StageRecord] = Field(default_factory=list)
    status: Literal[
        "extracted", "no_verifiable_claims", "unresolved_ambiguity", "validation_failed"
    ] = "no_verifiable_claims"


class ExtractionResult(Record):
    """Parsed document, ordered sentence results, flattened claims, and requested models."""

    document: Document
    sentences: list[SentenceResult] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    requested_models: dict[str, str] = Field(default_factory=dict)


__all__ = [
    "Claim",
    "Document",
    "ExtractionResult",
    "GeneratedClaims",
    "Record",
    "Rewrite",
    "Section",
    "Sentence",
    "SentenceResult",
    "Span",
    "StageRecord",
    "Text",
]
