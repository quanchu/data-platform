"""Composable, source-grounded APIs with no application-level file writes."""

from .comparison import compare_claims
from .document import (
    generate_document_headings,
    prepare_document,
    render_document,
    segment_document,
)
from .extraction import extract_one_pass, extract_structured_claims
from .models import (
    Assertion,
    ComparisonResult,
    Config,
    Evidence,
    HeadingFrame,
    PreparedDocument,
    Span,
    StructuredExtractionResult,
    Value,
)
from .retrieval import EvidenceIndex, build_evidence_index, retrieve_evidence

__all__ = [
    "Assertion",
    "ComparisonResult",
    "Config",
    "Evidence",
    "EvidenceIndex",
    "HeadingFrame",
    "PreparedDocument",
    "Span",
    "StructuredExtractionResult",
    "Value",
    "build_evidence_index",
    "compare_claims",
    "extract_one_pass",
    "extract_structured_claims",
    "generate_document_headings",
    "prepare_document",
    "render_document",
    "retrieve_evidence",
    "segment_document",
]
