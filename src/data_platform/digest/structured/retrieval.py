"""Reusable in-memory BM25 and dense evidence retrieval."""

import dataclasses
import hashlib
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

import numpy as np

from ..claim_store.index import embed_texts
from .models import Evidence, RunMetadata, Span


def tokens(text):
    """Normalize Unicode and case before extracting word tokens for lexical retrieval."""
    return re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold())


@dataclass
class EvidenceIndex:
    """In-memory section/assertion evidence with dense vectors, BM25 statistics, and provenance."""

    evidence: list[Evidence]
    matrix: np.ndarray
    term_counts: list[Counter]
    document_frequency: Counter
    average_length: float
    embedding_model: object
    runs: list[RunMetadata]


class RetrievalMatches(list):
    """Evidence sequence plus per-query embedding provenance; never mutates index."""

    def __init__(self, matches=(), *, runs=()):
        """Initialize ranked evidence and independent per-query embedding run records."""
        super().__init__(matches)
        self.runs = list(runs)


def _record(runs):
    """Create a callback that appends embedding usage and latency to the supplied run list."""
    def record(response, latency):
        """Capture one embedding response and its input-mode hash as run metadata."""
        runs.append(
            RunMetadata(
                stage="embedding",
                model=response.model_name,
                prompt_hash=hashlib.sha256(response.input_type.encode()).hexdigest(),
                usage=dataclasses.asdict(response.usage),
                latency_seconds=latency,
            )
        )

    return record


async def build_evidence_index(documents, extractions, *, embedding_model):
    """Embed sections and assertions from matching document/extraction pairs.

    Returns a reusable in-memory index with lexical statistics and embedding
    provenance. Mismatched documents or extraction counts raise ValueError.
    """
    documents, extractions = list(documents), list(extractions)
    if len(documents) != len(extractions):
        raise ValueError("Provide one extraction per document, in document order")
    evidence = []
    for i, (doc, extraction) in enumerate(zip(documents, extractions, strict=True)):
        if (
            doc.markdown != extraction.document.markdown
            or doc.source != extraction.document.source
        ):
            raise ValueError("Extraction does not belong to the supplied document")
        document_id = f"d{i}"
        for section in doc.sections:
            evidence.append(
                Evidence(
                    id=f"{document_id}:{section.id}",
                    document_id=document_id,
                    kind="section",
                    text=section.text,
                    spans=[
                        Span(start=section.start, end=section.end, text=section.text)
                    ],
                )
            )
        for assertion in extraction.assertions:
            context = [
                Span(start=s.start, end=s.end, text=s.text)
                for s in doc.sections
                if any(e.start < s.end and s.start < e.end for e in assertion.evidence)
            ]
            evidence.append(
                Evidence(
                    id=f"{document_id}:{assertion.id}",
                    document_id=document_id,
                    kind="assertion",
                    text=assertion.text,
                    spans=assertion.evidence,
                    context=context,
                    assertion=assertion,
                )
            )
    runs = []
    vectors = await embed_texts(
        [e.text for e in evidence], embedding_model, on_result=_record(runs)
    )
    counts = [Counter(tokens(e.text)) for e in evidence]
    df = Counter(term for count in counts for term in count)
    return EvidenceIndex(
        evidence,
        np.stack(vectors) if vectors else np.empty((0, 0)),
        counts,
        df,
        sum(sum(c.values()) for c in counts) / max(1, len(counts)),
        embedding_model,
        runs,
    )


def bm25(query, index):
    """Compute a lexical BM25 score for each indexed evidence item."""
    result = []
    n = len(index.evidence)
    for count in index.term_counts:
        length = sum(count.values())
        score = 0.0
        for term in set(tokens(query)):
            frequency = count[term]
            idf = math.log(
                1
                + (n - index.document_frequency[term] + 0.5)
                / (index.document_frequency[term] + 0.5)
            )
            denominator = frequency + 1.5 * (
                0.25 + 0.75 * length / (index.average_length or 1)
            )
            score += idf * frequency * 2.5 / denominator
        result.append(score)
    return np.asarray(result)


async def retrieve_evidence(query, index, *, top_k=20, mode="hybrid"):
    """Rank and deduplicate evidence using dense retrieval or hybrid reciprocal-rank fusion.

    Embeds the query once and returns at most top_k matches with per-query usage
    records. Does not mutate the index; invalid settings or dimensions raise
    ValueError, and an empty index requires no provider call.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if mode not in {"hybrid", "dense"}:
        raise ValueError("mode must be hybrid or dense")
    if not index.evidence:
        return RetrievalMatches()
    runs = []
    vector = (
        await embed_texts(
            [query], index.embedding_model, query=True, on_result=_record(runs)
        )
    )[0]
    if len(vector) != index.matrix.shape[1]:
        raise ValueError("Query embedding dimension differs from index")
    dense = index.matrix @ vector
    rankings = [np.argsort(-dense, kind="stable")]
    if mode == "hybrid":
        lexical = bm25(query, index)
        rankings.append(
            [i for i in np.argsort(-lexical, kind="stable") if lexical[i] > 0]
        )
    fused = np.zeros(len(index.evidence))
    for ranking in rankings:
        for rank, i in enumerate(ranking):
            fused[i] += 1 / (60 + rank + 1)
    selected, seen = [], set()
    for i in np.argsort(-fused, kind="stable"):
        e = index.evidence[i]
        key = (e.document_id, tuple((s.start, s.end) for s in e.spans), e.text)
        if key not in seen:
            selected.append(e.model_copy(update={"score": float(fused[i])}))
            seen.add(key)
        if len(selected) == top_k:
            break
    return RetrievalMatches(selected, runs=runs)
