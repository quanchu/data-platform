#!/usr/bin/env python3
"""File-oriented entry points for the in-memory digest API."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from data_platform.digest.structured import (
    Config,
    PreparedDocument,
    StructuredExtractionResult,
    build_evidence_index,
    compare_claims,
    extract_structured_claims,
    generate_document_headings,
    prepare_document,
    render_document,
    retrieve_evidence,
    segment_document,
)


def save_result(value, output=None, *, overwrite=False):
    text = (
        value
        if isinstance(value, str)
        else json.dumps(
            value.model_dump(mode="json") if hasattr(value, "model_dump") else value,
            ensure_ascii=False,
            indent=2,
        )
    )
    if output is None:
        print(text)
    else:
        with Path(output).open("w" if overwrite else "x", encoding="utf-8") as stream:
            stream.write(text)
            if not text.endswith("\n"):
                stream.write("\n")


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    for name in ("segment", "headings", "extract", "compare"):
        p = sub.add_parser(name)
        p.add_argument(
            "input",
            type=Path,
            help="Markdown for segment; prepared JSON for headings/extract; extraction JSON for compare",
        )
        p.add_argument("--output", type=Path)
        p.add_argument("--overwrite", action="store_true")
        p.add_argument("--model", default="openai:gpt-6-astra")
        p.add_argument("--batch-size", type=int, default=20)
        p.add_argument("--max-input-tokens", type=int, default=24000)
        if name == "segment":
            p.add_argument(
                "--backend", choices=("texttiling", "llm"), default="texttiling"
            )
            p.add_argument("--source")
            p.add_argument(
                "--heading-model",
                help="Classify plain source headings; enables model calls for TextTiling",
            )
        if name in {"segment", "headings"}:
            p.add_argument("--format", choices=("json", "markdown"), default="json")
        if name == "headings":
            p.add_argument("--language", choices=("en", "vi"), default="en")
        if name == "extract":
            p.add_argument("--analysis-model")
            p.add_argument("--audit", action="store_true")
            p.add_argument("--audit-model", help="Fixed-choice audit decision model")
            p.add_argument(
                "--audit-explanation-model", help="Explain flagged claims only"
            )
        if name == "compare":
            p.add_argument(
                "--evidence",
                type=Path,
                nargs="+",
                required=True,
                help="Corpus extraction JSON files",
            )
            p.add_argument("--embedding-model", default="openai:text-embedding-3-small")
            p.add_argument("--top-k", type=int, default=20)
    return root


async def run(args):
    config = Config(
        batch_size=args.batch_size,
        max_input_tokens=args.max_input_tokens,
        language=getattr(args, "language", "en"),
    )
    source = args.input.read_text(encoding="utf-8")
    if args.command == "segment":
        result = await segment_document(
            prepare_document(source, source=args.source),
            backend=args.backend,
            heading_model=args.heading_model,
            model=args.model,
            config=config,
        )
    elif args.command == "headings":
        result = await generate_document_headings(
            PreparedDocument.model_validate_json(source),
            model=args.model,
            config=config,
        )
    elif args.command == "extract":
        if (
            args.audit
            and (args.audit_model or "").startswith("typesafe:")
            and not os.getenv("TYPESAFE_API_KEY")
        ):
            raise RuntimeError(
                "Set TYPESAFE_API_KEY before extraction with TypeSafe auditing."
            )
        result = await extract_structured_claims(
            PreparedDocument.model_validate_json(source),
            analysis_model=args.analysis_model or args.model,
            extraction_model=args.model,
            audit=args.audit,
            audit_model=args.audit_model,
            audit_explanation_model=args.audit_explanation_model,
            config=config,
        )
    else:
        extraction = StructuredExtractionResult.model_validate_json(source)
        corpus = [
            StructuredExtractionResult.model_validate_json(
                p.read_text(encoding="utf-8")
            )
            for p in args.evidence
        ]
        index = await build_evidence_index(
            [e.document for e in corpus], corpus, embedding_model=args.embedding_model
        )
        candidates = {
            c.id: await retrieve_evidence(c.text, index, top_k=args.top_k)
            for c in extraction.assertions
        }
        result = await compare_claims(
            extraction.assertions,
            candidates,
            model=args.model,
            batch_size=args.batch_size,
            config=config,
        )
    if getattr(args, "format", None) == "markdown":
        result = render_document(result)
    save_result(result, args.output, overwrite=args.overwrite)


def main():
    args = parser().parse_args()
    load_dotenv()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
