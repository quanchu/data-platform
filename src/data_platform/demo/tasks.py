"""Thin adapters: live tasks use the same library APIs as notebooks."""

from dataclasses import asdict

from ..digest.source import parse_document
from .models import RunRequest


class Tasks:
    """Dispatch validated demo requests to segmentation and Claimify."""

    async def __call__(self, request: RunRequest) -> dict:
        """Execute the handler for the requested demo task and return JSON-ready data."""
        handlers = {
            "segmentation": self.segment,
            "claimify": self.claimify,
        }
        return await handlers[request.task](request)

    async def segment(self, request):
        """Segment Markdown with the selected backend and optional source or generated headings."""
        from ..digest.segmenter import texttiling
        from ..digest.segmenter.llm_e2e import llm_segment

        if request.method == "llm":
            markdown = await llm_segment(
                request.source,
                model=request.generation_model,
                format_source_headings=True,
            )
            return {"markdown": markdown, "sections": []}
        structure = (
            await texttiling.detect_document_structure(
                request.source,
                decision_model=request.generation_model,
                max_concurrency=request.max_concurrency,
            )
            if request.detect_headings
            else texttiling.parse_document_structure(request.source)
        )
        if request.method == "semantic":
            sections = await texttiling.segment_article_semantic(
                request.source,
                structure=structure,
                embedding_model=request.embedding_model,
                local_files_only=request.local_files_only,
                local_model_path=request.local_model_path,
            )
        else:
            sections = texttiling.segment_article(
                request.source, structure=structure, vectorizer=request.method
            )
        if request.generate_headings:
            sections = await texttiling.generate_headings(
                sections,
                article_text=request.source,
                model=request.generation_model,
                max_concurrency=request.max_concurrency,
            )
        return {
            "markdown": texttiling.render_markdown(sections),
            "sections": [asdict(s) for s in sections],
        }

    async def claimify(self, request):
        """Extract standalone claims using the requested decision and generation models."""
        from ..digest.claimify import extract_claims

        result = await extract_claims(
            request.source,
            question=request.question,
            decision_model=request.decision_model,
            generation_model=request.generation_model,
            max_concurrency=request.max_concurrency,
        )
        return result.model_dump(mode="json")

    def validate(self, request):
        """Validate structure and handoffs before starting a paid task."""
        if request.task == "claimify":
            parse_document(request.source)
        if not request.source.strip():
            raise ValueError("Choose an example or provide source text first.")
        return request
