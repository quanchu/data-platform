"""Typed contracts shared by hosted and caller-supplied OpenIE backends."""

from typing import Annotated, Any, Literal

from pydantic import Field, StringConstraints, model_validator

from ..source import Document, Record, Sentence, Span, Text


class Evidence(Record):
    """Reference to a sentence, document title, or section subtitle supporting a replacement."""

    source: Literal["sentence", "title", "subtitle"]
    sentence_index: int | None = None

    @model_validator(mode="after")
    def check_source(self):
        """Require a sentence index exactly when the evidence source is a sentence."""
        if (self.source == "sentence") != (self.sentence_index is not None):
            raise ValueError("Only sentence evidence requires a sentence_index")
        return self


class Replacement(Record):
    """Original mention, resolved replacement, and references supporting that rewrite."""

    original: Text
    replacement: Text
    evidence: list[Evidence] = Field(min_length=1)


class ResolvedSentence(Record):
    """Sentence text after reference resolution, with status and supported replacements."""

    sentence_index: int
    text: Annotated[str, StringConstraints(min_length=1)]
    status: Literal["resolved", "unchanged", "unresolved"]
    replacements: list[Replacement] = Field(default_factory=list)


class BackendMetadata(Record):
    """Backend identity, optional model name, and available provider usage."""

    backend: Text
    model: str | None = None
    usage: dict[str, Any] = Field(default_factory=dict)


class ResolutionOutput(Record):
    """Reference-resolution results covering the target sentences."""

    sentences: list[ResolvedSentence]


class ResolutionResponse(ResolutionOutput):
    """Reference-resolution output with backend provenance."""

    metadata: BackendMetadata


class Qualifier(Record):
    """Condition, scope, attribution, or other qualification attached to a proposition."""

    kind: Literal[
        "time", "location", "condition", "negation", "modality", "attribution", "other"
    ]
    text: Text


class Proposition(Record):
    """Subject-relation-object fact with standalone text and preserved qualifiers."""

    subject: Text
    relation: Text
    object: Text | None = None
    qualifiers: list[Qualifier] = Field(default_factory=list)
    text: Text


class PropositionOutput(Record):
    """Propositions extracted from one sentence."""

    propositions: list[Proposition]


class ExtractionResponse(PropositionOutput):
    """Extracted propositions with backend provenance."""

    metadata: BackendMetadata


class Claim(Proposition, Span):
    """Extracted proposition linked to the original sentence and section offsets."""

    section_index: int
    sentence_index: int


class StageRecord(Record):
    """Resolution or extraction output with its backend metadata."""

    stage: Literal["resolution", "extraction"]
    output: dict[str, Any]
    metadata: BackendMetadata


class SentenceResult(Sentence):
    """Original sentence, resolution result, extraction status, and generated claims."""

    resolution: ResolvedSentence
    status: Literal["extracted", "no_claims", "unresolved_ambiguity"]
    claims: list[Claim] = Field(default_factory=list)
    stages: list[StageRecord] = Field(default_factory=list)


class ExtractionResult(Record):
    """Document-level OpenIE results with ordered sentences and resolution traces."""

    document: Document
    sentences: list[SentenceResult] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    resolution_stages: dict[int, StageRecord] = Field(default_factory=dict)
