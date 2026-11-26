"""In-memory contracts. All offsets refer to original Markdown characters."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Record(BaseModel):
    """Immutable structured API record that forbids unexpected fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Span(Record):
    """Exact source quotation with half-open original character offsets."""

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text: str

    @model_validator(mode="after")
    def ordered(self):
        """Require ordered offsets whose interval length matches the quoted text."""
        if self.end < self.start or len(self.text) != self.end - self.start:
            raise ValueError("Span length must match its source text")
        return self


class RunMetadata(Record):
    """Model-stage identity, prompt hash, available usage, and elapsed call time."""

    stage: str
    model: str
    prompt_hash: str
    usage: dict = Field(default_factory=dict)
    latency_seconds: float = 0


class Config(Record):
    """Input budget, batch size, language, and concurrency settings for structured workflows."""

    max_input_tokens: int = Field(default=24000, gt=0)
    batch_size: int = Field(default=20, ge=1, le=20)
    language: Literal["en", "vi"] = "en"
    max_concurrency: int = Field(default=4, ge=1)


class Block(Span):
    """Identified source span representing one protected or prose Markdown block."""

    id: str
    kind: str


class HeadingFrame(Record):
    """Source-grounded factual heading components or a reason for manual review."""

    section_id: str
    subject: str = ""
    predicate: str = ""
    object_value: str = ""
    modality: Literal["asserted", "possible", "required", "unsupported"] = "asserted"
    negated: bool = False
    time_scope: str = ""
    attribution: str = ""
    evidence: list[Span] = Field(default_factory=list)
    review_reason: str = ""


class Section(Span):
    """Contiguous source blocks with boundary provenance and optional heading annotations."""

    id: str
    block_ids: list[str]
    boundary_reason: str
    kind: str = "prose"
    heading: str | None = None
    source_heading: Span | None = None
    frame: HeadingFrame | None = None
    review_flags: list[str] = Field(default_factory=list)


class PreparedDocument(Record):
    """Original Markdown partitioned into blocks and sections, with metadata and diagnostics."""

    markdown: str
    source: str | None = None
    publication_metadata: list[Span] = Field(default_factory=list)
    blocks: list[Block] = Field(default_factory=list)
    sections: list[Section] = Field(default_factory=list)
    runs: list[RunMetadata] = Field(default_factory=list)
    diagnostics: list[dict] = Field(default_factory=list)

    @model_validator(mode="after")
    def source_alignment(self):
        """Validate exact source partitions, block order, unique IDs, and metadata quotations."""
        for items in (self.blocks, self.sections):
            cursor = 0
            ids = set()
            for item in items:
                if (
                    item.id in ids
                    or item.start != cursor
                    or self.markdown[item.start : item.end] != item.text
                ):
                    raise ValueError(
                        "Blocks and sections must uniquely partition original source"
                    )
                ids.add(item.id)
                cursor = item.end
            if cursor != len(self.markdown):
                raise ValueError("Blocks and sections must cover original source")
        if [id for s in self.sections for id in s.block_ids] != [
            b.id for b in self.blocks
        ]:
            raise ValueError("Sections must partition blocks in source order")
        for metadata in self.publication_metadata:
            if self.markdown[metadata.start : metadata.end] != metadata.text:
                raise ValueError("Publication metadata must match source")
        return self


class Group(Record):
    """Ordered block IDs grouped into a section with an explicit boundary reason."""

    block_ids: list[str]
    reason: str = Field(min_length=1)


class BoundaryPlan(Record):
    """Proposed ordered groups covering all supplied source blocks."""

    groups: list[Group]


class HeadingPlan(Record):
    """Generated factual heading frames for the requested section IDs."""

    frames: list[HeadingFrame]


class Target(Span):
    """Source extraction unit with a section ID and contextual evidence spans."""

    id: str
    section_id: str
    kind: str
    context: list[Span] = Field(default_factory=list)


class Element(Record):
    """Selected factual content tied to a target and supporting source quotations."""

    id: str
    target_id: str
    text: str
    evidence: list[Span]
    unresolved: bool = False


class Exclusion(Record):
    """Excluded target or element ID with an explicit reason."""

    id: str
    reason: str = Field(min_length=1)


class Selection(Record):
    """Selected factual elements and accounted-for excluded targets."""

    elements: list[Element]
    excluded_targets: list[Exclusion]


class Value(Record):
    """Original quantity or date with optional conservative normalization and evidence."""

    original: str
    normalized: str | None = None
    kind: Literal["number", "date", "text"] = "text"
    unit: str | None = None
    normalization_evidence: list[Span] = Field(default_factory=list)
    normalization_note: str | None = None


class Assertion(Record):
    """Structured factual claim preserving arguments, qualifications, attribution, and evidence."""

    id: str
    element_ids: list[str]
    text: str
    predicate: str = Field(min_length=1)
    arguments: dict[str, str]
    values: list[Value] = Field(default_factory=list)
    negated: bool = False
    modality: str = "asserted"
    conditions: list[str] = Field(default_factory=list)
    attribution: str | None = None
    evidence: list[Span]
    unresolved: bool = False


class Assertions(Record):
    """Generated assertions and explicit exclusions of selected elements."""

    assertions: list[Assertion]
    excluded_elements: list[Exclusion]


AuditCategory = Literal[
    "supported",
    "unsupported",
    "lost_qualification",
    "changed_attribution",
    "subjective_content",
    "invented_source_wrapper",
    "uncertain",
]


class AuditExplanation(Record):
    """Concise explanation for a flagged assertion identified by ID."""

    assertion_id: str
    reason: str = Field(min_length=1)


class AuditExplanations(Record):
    """Explanations covering the supplied flagged assertion IDs."""

    items: list[AuditExplanation]


class AuditItem(Record):
    """Assertion support decision with an optional issue category and review explanation."""

    assertion_id: str
    supported: bool
    reason: str
    issue_category: AuditCategory | None = None


class Audit(Record):
    """Audit decisions covering the supplied assertions."""

    items: list[AuditItem]


class StructuredExtractionResult(Record):
    """Source document, extraction accounting, assertions, audit decisions, and run metadata."""

    document: PreparedDocument
    targets: list[Target]
    selections: list[Selection]
    assertions: list[Assertion]
    excluded_elements: list[Exclusion]
    unsupported: list[Exclusion]
    runs: list[RunMetadata]
    audits: list[AuditItem] = Field(default_factory=list)


class Evidence(Record):
    """Retrievable source section or assertion with provenance, context, and ranking score."""

    id: str
    document_id: str
    kind: Literal["section", "assertion"]
    text: str
    spans: list[Span]
    context: list[Span] = Field(default_factory=list)
    assertion: Assertion | None = None
    score: float = 0


class PairDecision(Record):
    """Compact claim/candidate verdict and optional conflict type without generated citations."""

    assertion_id: str
    evidence_id: str
    verdict: Literal["conflict", "no_conflict", "uncertain"]
    conflict_type: (
        Literal["value", "date", "entity", "negation", "modality", "other"] | None
    ) = None


class Decisions(Record):
    """Compact decisions covering supplied claim/candidate pairs."""

    decisions: list[PairDecision]


class ComparisonResult(Record):
    """Pair decisions, claim IDs lacking candidates, and comparison run metadata."""

    decisions: list[PairDecision]
    missing_candidates: list[str]
    runs: list[RunMetadata]


class RetrievalHandoff(Record):
    """Serializable extraction and candidate evidence passed from retrieval to comparison."""

    query: StructuredExtractionResult
    references: list[PreparedDocument]
    candidates: dict[str, list[Evidence]]
    runs: list[RunMetadata]
