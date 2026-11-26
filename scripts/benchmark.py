#!/usr/bin/env python3
"""Load a benchmark manifest and optionally save comparative evaluation reports."""

import argparse
import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv

if __package__:
    from .run import save_result
else:
    from run import save_result

from data_platform.digest.structured import Config
from data_platform.digest.structured.benchmark import ARMS, BenchmarkCase, run_benchmark


def load_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    cases = []
    for raw in manifest["cases"]:
        data = dict(raw)
        if "markdown_path" in data:
            data["markdown"] = (path.parent / data.pop("markdown_path")).read_text(
                encoding="utf-8"
            )
        if "corpus_paths" in data:
            data["corpus"] = {
                id: (path.parent / file).read_text(encoding="utf-8")
                for id, file in data.pop("corpus_paths").items()
            }
        cases.append(BenchmarkCase.model_validate(data))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--analysis-model", required=True)
    parser.add_argument("--extraction-model", required=True)
    parser.add_argument("--comparison-model", required=True)
    parser.add_argument("--embedding-model", default="openai:text-embedding-3-small")
    parser.add_argument("--max-input-tokens", type=int, default=24000)
    args = parser.parse_args()
    load_dotenv()
    report = asyncio.run(
        run_benchmark(
            load_manifest(args.manifest),
            repeats=args.repeats,
            arms=args.arms,
            analysis_model=args.analysis_model,
            extraction_model=args.extraction_model,
            comparison_model=args.comparison_model,
            embedding_model=args.embedding_model,
            config=Config(max_input_tokens=args.max_input_tokens),
        )
    )
    save_result(report, args.output, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
