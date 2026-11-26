"""Compatibility exports for shared text utilities."""

from ..._text.quotations import (
    QuotationSpan,
    body_spans,
    paragraph_spans,
    prose_paragraphs,
    quotation_spans,
)

__all__ = [  # noqa: RUF022 -- preserve the public export order
    "QuotationSpan",
    "paragraph_spans",
    "quotation_spans",
    "body_spans",
    "prose_paragraphs",
]
