"""Public and persisted contracts captured before the structural refactor."""

import importlib
import inspect
import json
import subprocess
import sys
import unittest
from pathlib import Path

from support import models

from data_platform.digest import claimify
from data_platform.digest.segmenter import texttiling
from data_platform.digest.source import parse_document

SOURCE = "# Báo cáo\n\n## Acme\n\nAcme plans two factories in 2028.\n\n## Results\n\nRevenue grew.\n"
FIXTURE = Path(__file__).parent / "fixtures/refactor/contracts.json"


async def contracts():
    decision, generation, calls = models()
    result = await claimify.extract_claims(
        SOURCE, decision_model=decision, generation_model=generation, max_concurrency=1
    )
    return {
        "document": parse_document(SOURCE).model_dump(mode="json"),
        "claimify": result.model_dump(mode="json"),
        "requests": calls,
        "schemas": {
            "claimify": claimify.ExtractionResult.model_json_schema(),
        },
        "exports": {m.__name__: m.__all__ for m in (claimify, texttiling)},
        "signatures": {
            name: str(inspect.signature(fn))
            for name, fn in {
                "claimify": claimify.extract_claims,
                "segment_article": texttiling.segment_article,
                "texttiling_segement": texttiling.texttiling_segement,
            }.items()
        },
    }


class CompatibilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_captured_contracts(self):
        actual = json.loads(json.dumps(await contracts()))
        self.assertEqual(actual, json.loads(FIXTURE.read_text(encoding="utf-8")))

    def test_source_parsing_does_not_import_segmentation_or_providers(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from data_platform.digest.source import parse_document; "
                "parse_document('# T\\n## S\\nA fact.'); "
                "assert 'pydantic_ai' not in sys.modules; "
                "assert 'data_platform.digest.segmenter' not in sys.modules",
            ],
            check=True,
        )

    def test_prompts_unchanged(self):
        expected = json.loads(FIXTURE.with_name("prompt_values.json").read_text())
        for path, value in expected.items():
            parts = path.split(".")
            if parts[-2][:1].isupper():
                module = importlib.import_module(
                    "data_platform.digest." + ".".join(parts[:-2])
                )
                actual = getattr(module, parts[-2]).model_fields[parts[-1]].description
            else:
                module_name = ".".join(parts[:-1])
                if module_name == "claimify.extractor":
                    module_name = "claimify.prompts"
                module = importlib.import_module("data_platform.digest." + module_name)
                actual = getattr(module, parts[-1])
            with self.subTest(prompt=path):
                self.assertEqual(actual, value)
