"""Synthetic, provider-free contracts for the composable workflow."""

import builtins
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic_ai.messages import ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel
from support import Embeddings

from data_platform.digest.structured import *
from data_platform.digest.structured.benchmark import (
    BenchmarkCase,
    GoldConflict,
    InferenceCase,
    family_split,
    infer_case,
    run_benchmark,
)
from data_platform.digest.structured.document import _validate_plan, render_heading
from data_platform.digest.structured.extraction import (
    extraction_targets,
    validate_assertions,
)
from data_platform.digest.structured.models import (
    Assertions,
    BoundaryPlan,
    Element,
    Group,
    Selection,
)
from data_platform.digest.structured.runtime import InputBudgetError


def model(callback):
    def respond(messages, info):
        payload = next(
            json.loads(p.content)
            for m in reversed(messages)
            for p in m.parts
            if isinstance(p, UserPromptPart)
        )
        tool = info.output_tools[0]
        return ModelResponse(
            parts=[
                ToolCallPart(tool.name, callback(payload, tool.parameters_json_schema))
            ],
            model_name="fixture",
        )

    return FunctionModel(respond)


def fixture(payload, schema):
    fields = schema["properties"]
    if "elements" in fields:
        return {
            "elements": [
                {
                    "id": t["id"],
                    "target_id": t["id"],
                    "text": t["text"],
                    "evidence": [{k: t[k] for k in ("start", "end", "text")}],
                }
                for t in payload["targets"]
            ],
            "excluded_targets": [],
        }
    if "assertions" in fields:
        elements = payload.get("selection", {}).get("elements") or [
            dict(t, evidence=[{k: t[k] for k in ("start", "end", "text")}])
            for t in payload["targets"]
        ]
        return {
            "assertions": [
                {
                    "id": f"a{i}",
                    "element_ids": [e["id"]],
                    "text": e["text"],
                    "predicate": "reports",
                    "arguments": {"statement": e["text"]},
                    "evidence": e["evidence"],
                }
                for i, e in enumerate(elements)
            ],
            "excluded_elements": [],
        }
    if "decisions" in fields:
        return {
            "decisions": [
                {
                    "assertion_id": p["claim"]["id"],
                    "evidence_id": p["evidence"]["id"],
                    "verdict": "conflict",
                    "conflict_type": "value",
                }
                for p in payload["pairs"]
            ]
        }
    if "items" in fields:
        return {
            "items": [
                {"assertion_id": a["id"], "supported": True, "reason": "grounded"}
                for a in payload["assertions"]
            ]
        }
    if "verdict" in fields:
        return {"verdict": "fully_verifiable"}
    if "referential" in fields:
        return {"referential": "absent", "structural": "absent", "expand_names": False}
    if "text" in fields:
        return {"text": payload["target_sentence"].strip()}
    if "claims" in fields:
        return {"claims": [payload["clarified_text"].strip()]}
    return {key: True for key in fields}


class Documents(unittest.IsolatedAsyncioTestCase):
    async def test_lossless_containers_and_quotes(self):
        source = "# Title\n\nPublished: 2024-01-02\n\nIntro:\n\n- A\n\n  > nested quote\n\n- B\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n```\ncode\n\nmore\n```\n\n“First,” Ann said. “Second,” Ann said.\n"
        doc = prepare_document(source, source="fixture")
        self.assertEqual("".join(b.text for b in doc.blocks), source)
        self.assertEqual(len([b for b in doc.blocks if b.kind == "quote"]), 2)
        self.assertEqual(len([b for b in doc.blocks if b.kind == "list"]), 1)
        self.assertEqual(len(doc.publication_metadata), 1)
        result = await segment_document(doc, backend="texttiling")
        self.assertEqual(render_document(result), source)
        self.assertEqual(len([s for s in result.sections if s.kind == "quote"]), 2)
        for b in doc.blocks:
            self.assertEqual(source[b.start : b.end], b.text)
        self.assertEqual(doc.runs, [])

    async def test_no_four_paragraph_cap(self):
        source = "\n\n".join(["same words."] * 10)
        result = await segment_document(prepare_document(source), backend="texttiling")
        self.assertEqual(len(result.sections), 1)

    async def test_boundaries_budget_and_retry(self):
        doc = prepare_document("Alpha.\n\n“Quote,” Ann said.\n\nBeta.")
        with self.assertRaises(ValueError):
            _validate_plan(
                BoundaryPlan(
                    groups=[Group(block_ids=[b.id for b in doc.blocks], reason="bad")]
                ),
                doc.blocks,
            )
        calls = []

        def respond(payload, schema):
            if "candidates" in payload:
                return {"decisions": [False for _ in payload["candidates"]]}
            calls.append(payload)
            return {
                "groups": []
                if len(calls) == 1
                else [
                    {"block_ids": [b["id"]], "reason": "source"}
                    for b in payload["blocks"]
                ]
            }

        result = await segment_document(doc, backend="llm", model=model(respond))
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(result.runs[0].prompt_hash), 64)
        with self.assertRaises(InputBudgetError):
            await segment_document(
                doc,
                backend="llm",
                model=model(respond),
                config=Config(max_input_tokens=10),
            )
        self.assertEqual(len(calls), 2)

    async def test_headings_and_review(self):
        doc = prepare_document("# Existing\n\nAcme earns 10.\n\nUnclear.")

        def respond(payload, schema):
            return {
                "frames": [
                    {
                        "section_id": s["id"],
                        "subject": "Acme",
                        "predicate": "earns",
                        "object_value": "10",
                        "evidence": [{k: s[k] for k in ("start", "end", "text")}],
                    }
                    if i == 0
                    else {"section_id": s["id"], "review_reason": "No factual heading"}
                    for i, s in enumerate(payload["sections"])
                ]
            }

        result = await generate_document_headings(doc, model=model(respond))
        self.assertIsNone(result.sections[0].heading)
        self.assertEqual(result.sections[1].heading, "Acme earns 10")
        self.assertTrue(result.sections[2].review_flags)
        self.assertIsNone(doc.sections[1].heading)
        self.assertIn("# Existing", render_document(result))
        frame = HeadingFrame(
            section_id="s1",
            subject="Acme",
            predicate="earn",
            object_value="10",
            modality="possible",
            negated=True,
        )
        self.assertEqual(render_heading(frame), "Acme may not earn 10")
        self.assertIn("có thể không", render_heading(frame, "vi"))


class Extraction(unittest.IsolatedAsyncioTestCase):
    async def test_context_tables_audit_no_writes(self):
        doc = prepare_document(
            "# Title\n\nPublished: 2024-01-01\n\nAcme is a company.\n\n## Expansion\n\nIt may open 2 sites.\n\n| Name | Count |\n|---|---|\n| Acme | 2 |\n\n```\nunsupported\n```"
        )
        targets, unsupported = extraction_targets(doc)
        self.assertEqual(len([t for t in targets if t.kind == "table_row"]), 1)
        self.assertEqual(len(unsupported), 1)
        # Cross-section context includes headings and neighboring evidence.
        target = next(t for t in targets if t.text.startswith("It"))
        self.assertTrue(any("Acme is a company" in s.text for s in target.context))
        with patch.object(
            builtins, "open", side_effect=AssertionError("filesystem access")
        ):
            result = await extract_structured_claims(
                doc,
                analysis_model=model(fixture),
                extraction_model=model(fixture),
                audit=True,
            )
        self.assertEqual(len(result.assertions), len(targets))
        self.assertEqual(len(result.runs), 3)
        self.assertEqual(len(result.audits), len(targets))
        self.assertEqual(len({a.id for a in result.assertions}), len(targets))

    async def test_batch_limit(self):
        doc = prepare_document("\n\n".join(f"Fact {i}." for i in range(21)))
        result = await extract_structured_claims(
            doc,
            analysis_model=model(fixture),
            extraction_model=model(fixture),
            config=Config(max_input_tokens=100000),
        )
        self.assertEqual(len(result.runs), 4)

    def test_normalization_ambiguity_and_coverage(self):
        doc = prepare_document("Acme may earn 10.")
        targets, _ = extraction_targets(doc)
        span = Span(start=0, end=len(doc.markdown), text=doc.markdown)
        selected = Selection(
            elements=[
                Element(
                    id="e",
                    target_id="t0",
                    text=span.text,
                    evidence=[span],
                    unresolved=True,
                )
            ],
            excluded_targets=[],
        )
        assertion = Assertion(
            id="a",
            element_ids=["e"],
            text=span.text,
            predicate="earn",
            arguments={"subject": "Acme"},
            evidence=[span],
            modality="possible",
            unresolved=True,
            values=[Value(original="10", normalized="10", kind="number")],
        )
        validate_assertions(
            Assertions(assertions=[assertion], excluded_elements=[]),
            selected,
            targets,
            doc.markdown,
        )
        for bad in (
            assertion.model_copy(update={"unresolved": False}),
            assertion.model_copy(
                update={
                    "values": [Value(original="10", normalized="100", kind="number")]
                }
            ),
        ):
            with self.assertRaises(ValueError):
                validate_assertions(
                    Assertions(assertions=[bad], excluded_elements=[]),
                    selected,
                    targets,
                    doc.markdown,
                )
        with self.assertRaises(ValueError):
            validate_assertions(
                Assertions(assertions=[], excluded_elements=[]),
                selected,
                targets,
                doc.markdown,
            )


class RetrievalComparison(unittest.IsolatedAsyncioTestCase):
    async def test_changed_fact_and_complete_pairs(self):
        doc = prepare_document("Acme revenue is 10 in Hanoi.", source="original")
        extraction = await extract_one_pass(doc, model=model(fixture))
        index = await build_evidence_index(
            [doc], [extraction], embedding_model=Embeddings()
        )
        matches = await retrieve_evidence("Acme revenue is 20 in London.", index)
        self.assertEqual({e.kind for e in index.evidence}, {"section", "assertion"})
        self.assertEqual(len(matches), 1)  # identical source evidence is deduplicated
        query = extraction.assertions[0].model_copy(
            update={"arguments": {"statement": "Acme revenue is 20 in London."}}
        )
        result = await compare_claims([query], matches, model=model(fixture))
        self.assertEqual(len(result.decisions), len(matches))
        self.assertTrue(all(d.verdict == "conflict" for d in result.decisions))
        missing = await compare_claims([query], [], model=model(fixture))
        self.assertEqual(missing.missing_candidates, [query.id])
        exact = await compare_claims(
            extraction.assertions,
            [e for e in index.evidence if e.assertion],
            model=model(lambda *_: self.fail("exact equivalence called model")),
        )
        self.assertFalse(exact.runs)

    async def test_omitted_pairs_retry(self):
        doc = prepare_document("A earns 10.")
        extraction = await extract_one_pass(doc, model=model(fixture))
        index = await build_evidence_index(
            [doc], [extraction], embedding_model=Embeddings()
        )
        calls = []

        def respond(payload, schema):
            calls.append(payload)
            return {"decisions": []} if len(calls) == 1 else fixture(payload, schema)

        result = await compare_claims(
            extraction.assertions, index.evidence[:1], model=model(respond)
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(result.decisions), 1)


class Benchmark(unittest.IsolatedAsyncioTestCase):
    async def test_synthetic_harness_and_leakage(self):
        source = "Acme revenue is 10."
        query = "Acme revenue is 20."
        case = BenchmarkCase(
            id="edited",
            family="family",
            markdown=query,
            corpus={"original": source},
            gold=[
                GoldConflict(
                    evidence_source="original",
                    conflict_type="value",
                    query_span=Span(start=0, end=len(query), text=query),
                    evidence_span=Span(start=0, end=len(source), text=source),
                )
            ],
            pair_mappings={"secret": "GOLD"},
            edit_spans=[],
        )
        seen = []

        def respond(payload, schema):
            seen.append(json.dumps(payload))
            return fixture(payload, schema)

        report = await run_benchmark(
            [case],
            repeats=2,
            arms=("legacy", "one_pass", "alignment", "improved", "correct_evidence"),
            analysis_model=model(respond),
            extraction_model=model(respond),
            comparison_model=model(respond),
            embedding_model=Embeddings(),
        )
        self.assertNotIn("GOLD", "".join(seen))
        self.assertNotIn("correct_evidence", report["arms"])
        self.assertEqual(report["arms"]["improved"]["exact_prediction_stability"], 1)
        self.assertEqual(
            report["arms"]["alignment"]["repeats"][0]["metrics"]["conflict_recall"], 1
        )
        splits = family_split([case, case.model_copy(update={"id": "sibling"})])
        self.assertTrue(
            any(set(ids) == {"edited", "sibling"} for ids in splits.values())
        )
        with self.assertRaises(ValueError):
            await infer_case(
                InferenceCase(id="x", markdown=query, corpus={}),
                arm="improved",
                analysis_model=None,
                extraction_model=None,
                embedding_model=None,
                comparison_model=None,
                diagnostic_gold=case.gold,
            )

    def test_script_saving(self):
        from scripts.run import save_result

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            save_result({"value": 1}, path)
            with self.assertRaises(FileExistsError):
                save_result({"value": 2}, path)
            save_result({"value": 2}, path, overwrite=True)
            self.assertEqual(json.loads(path.read_text()), {"value": 2})


class Compatibility(unittest.TestCase):
    def test_legacy_prompt_wording(self):
        import hashlib
        import runpy

        root = Path(__file__).resolve().parents[1]
        hashes = json.loads((root / "tests/legacy_prompt_hashes.json").read_text())
        for key, expected in hashes.items():
            path, name = key.split(":")
            self.assertEqual(
                hashlib.sha256(runpy.run_path(root / path)[name].encode()).hexdigest(),
                expected,
            )


class EndToEnd(unittest.IsolatedAsyncioTestCase):
    async def test_all_new_apis_avoid_filesystem_writes(self):
        def headings(payload, schema):
            return {
                "frames": [
                    {"section_id": s["id"], "review_reason": "Manual review"}
                    for s in payload["sections"]
                ]
            }

        with (
            patch.object(builtins, "open", side_effect=AssertionError("file access")),
            patch.object(Path, "open", side_effect=AssertionError("path access")),
            patch("sqlite3.connect", side_effect=AssertionError("database access")),
        ):
            document = prepare_document("Acme revenue is 10.")
            segmented = await segment_document(document, backend="texttiling")
            headed = await generate_document_headings(segmented, model=model(headings))
            self.assertEqual(render_document(headed), document.markdown)
            extracted = await extract_structured_claims(
                headed, analysis_model=model(fixture), extraction_model=model(fixture)
            )
            index = await build_evidence_index(
                [headed], [extracted], embedding_model=Embeddings()
            )
            original_runs = list(index.runs)
            matches = await retrieve_evidence("Acme revenue is 20.", index)
            result = await compare_claims(
                extracted.assertions, matches, model=model(fixture)
            )
            self.assertTrue(result.decisions)
            self.assertEqual(index.runs, original_runs)
            self.assertTrue(matches.runs)

    def test_manifest_and_invalid_source_spans(self):
        from scripts.benchmark import load_manifest

        cases = load_manifest(
            Path(__file__).parent / "fixtures/structured-benchmark.json"
        )
        self.assertEqual(len(cases), 3)
        from pydantic import ValidationError

        with self.assertRaises(ValidationError):
            Span(start=0, end=9, text="wrong")
        document = prepare_document("Original source.").model_dump()
        document["blocks"][0]["text"] = "Corrupt content."
        with self.assertRaises(ValidationError):
            PreparedDocument.model_validate(document)

    async def test_diagnostics_and_code_exclusion(self):
        source = "\n\n".join(
            [
                "apple orchard harvest " * 30,
                "apple fruit " * 30,
                "ocean waves ship " * 30,
                "ocean boats " * 30,
            ]
        )
        document = await segment_document(
            prepare_document(source), backend="texttiling"
        )
        self.assertTrue(document.diagnostics)
        self.assertTrue(document.diagnostics[0]["similarity"])
        self.assertTrue(document.diagnostics[0]["depths"])
        self.assertEqual(render_document(document), source)
        code = "```\n" + "irrelevant code " * 100 + "\n```\n"
        only_code = await segment_document(prepare_document(code), backend="texttiling")
        self.assertEqual(only_code.diagnostics, [])


class SourceHeadings(unittest.IsolatedAsyncioTestCase):
    async def test_existing_subheading_is_not_duplicated(self):
        document = await segment_document(
            prepare_document("# Title\n\n## Original heading\n\nAcme earns 10."),
            backend="texttiling",
        )
        self.assertIsNotNone(document.sections[-1].source_heading)
        headed = await generate_document_headings(
            document,
            model=model(lambda *_: self.fail("Existing source heading was replaced")),
        )
        self.assertEqual(render_document(headed), document.markdown)


class DatePrecision(unittest.IsolatedAsyncioTestCase):
    async def test_extraction_preserves_year_without_retry(self):
        calls = []

        def respond(payload, schema):
            calls.append(schema["properties"])
            output = fixture(payload, schema)
            if "assertions" in output:
                for assertion in output["assertions"]:
                    assertion["values"] = [
                        {"original": "2024", "normalized": "2024", "kind": "date"}
                    ]
            return output

        result = await extract_structured_claims(
            prepare_document("Acme reported revenue of USD 10 million for 2024."),
            analysis_model=model(respond),
            extraction_model=model(respond),
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(result.assertions[0].values[0].normalized, "2024")

    def test_date_formats_preserve_precision_and_calendar(self):
        cases = [
            ("2024", "2024", True),
            ("2024-12", "2024-12", True),
            ("2024-02-29", "2024-02-29", True),
            ("December 31, 2024", "2024-12-31", True),
            ("2024", None, True),
            ("2024", "2024-01-01", False),
            ("2024-12", "2024-12-01", False),
            ("2024-12-31", "2024", False),
            ("2024", "2025", False),
            ("0000", "0000", False),
            ("2024-13", "2024-13", False),
            ("2023-02-29", "2023-02-29", False),
            ("20241231", "20241231", False),
            ("03/04/2024", "2024-03-04", False),
        ]
        for original, normalized, valid in cases:
            with self.subTest(original=original, normalized=normalized):
                document = prepare_document(f"Acme reported results for {original}.")
                targets, _ = extraction_targets(document)
                span = Span(start=0, end=len(document.markdown), text=document.markdown)
                selection = Selection(
                    elements=[
                        Element(
                            id="e0", target_id="t0", text=span.text, evidence=[span]
                        )
                    ],
                    excluded_targets=[],
                )
                assertion = Assertion(
                    id="a0",
                    element_ids=["e0"],
                    text=span.text,
                    predicate="reported",
                    arguments={"subject": "Acme"},
                    evidence=[span],
                    values=[
                        Value(original=original, normalized=normalized, kind="date")
                    ],
                )
                output = Assertions(assertions=[assertion], excluded_elements=[])
                if valid:
                    validate_assertions(output, selection, targets, document.markdown)
                else:
                    with self.assertRaises(ValueError):
                        validate_assertions(
                            output, selection, targets, document.markdown
                        )


class HeadingClassification(unittest.IsolatedAsyncioTestCase):
    async def test_confirmed_plain_heading_and_preview(self):
        source = "# Report\n\nABOUT VINGROUP\n\nVingroup operates companies.\n"

        def respond(payload, schema):
            return {
                "decisions": [
                    c["text"].strip() == "ABOUT VINGROUP" for c in payload["candidates"]
                ]
            }

        doc = await segment_document(
            prepare_document(source), backend="texttiling", heading_model=model(respond)
        )
        self.assertEqual(doc.sections[1].kind, "heading")
        self.assertIsNotNone(doc.sections[2].source_heading)
        self.assertEqual(render_document(doc), source)
        self.assertIn(
            "## ABOUT VINGROUP", render_document(doc, format_source_headings=True)
        )
        headed = await generate_document_headings(
            doc, model=model(lambda *_: self.fail("duplicate heading"))
        )
        self.assertEqual(render_document(headed), source)


class ExtractionBudgetSplitting(unittest.IsolatedAsyncioTestCase):
    async def test_second_pass_and_audit_split_without_reselection(self):
        from data_platform.digest.structured import extraction as module
        from data_platform.digest.structured.runtime import check_budget as real_check

        stages = []

        def budget(stage, payload, schema, config):
            if stage == "extract" and len(payload["targets"]) > 1:
                raise InputBudgetError("fixture second-pass overflow")
            if stage == "audit" and len(payload["assertions"]) > 1:
                raise InputBudgetError("fixture audit overflow")
            return real_check(stage, payload, schema, config)

        def respond(payload, schema):
            stages.append(set(schema["properties"]))
            return fixture(payload, schema)

        with patch.object(module, "check_budget", side_effect=budget):
            result = await extract_structured_claims(
                prepare_document("Acme earns 10.\n\nAcme operates 2 sites."),
                analysis_model=model(respond),
                extraction_model=model(respond),
                audit=True,
            )
        self.assertEqual(sum("elements" in s for s in stages), 1)
        self.assertEqual(len(result.assertions), 2)
        self.assertEqual(len(result.audits), 2)
        self.assertEqual(len({a.id for a in result.assertions}), 2)


class NumericExpressions(unittest.IsolatedAsyncioTestCase):
    async def extract_value(self, original, normalized, unit=None):
        calls = []

        def respond(payload, schema):
            calls.append(schema["properties"])
            output = fixture(payload, schema)
            if "assertions" in output:
                output["assertions"][0]["values"] = [
                    {
                        "original": original,
                        "normalized": normalized,
                        "kind": "number",
                        "unit": unit,
                    }
                ]
            return output

        result = await extract_structured_claims(
            prepare_document(f"Acme reported {original} guests."),
            analysis_model=model(respond),
            extraction_model=model(respond),
        )
        self.assertEqual(len(calls), 2)
        return result.assertions[0].values[0]

    async def test_exact_scaled_and_word_quantities(self):
        for original, normalized, unit in [
            ("165 million", "165000000", "guests"),
            ("165 million", "165", "million guests"),
            ("1.5 billion", "1500000000", "guests"),
            ("three", "3", "guests"),
            ("20,000", "20000", "guests"),
        ]:
            with self.subTest(original=original, unit=unit):
                value = await self.extract_value(original, normalized, unit)
                self.assertEqual(value.normalized, normalized)
                self.assertIsNone(value.normalization_note)

    async def test_unsupported_quantities_retain_source_and_review_note(self):
        for original in [
            "more than 450",
            "about 165 million",
            "10–20",
            "1,5",
            "57th",
            "USD 10 million",
        ]:
            with self.subTest(original=original):
                value = await self.extract_value(original, "450")
                self.assertEqual(value.original, original)
                self.assertIsNone(value.normalized)
                self.assertTrue(value.normalization_note)

    async def test_wrong_known_conversion_remains_an_error(self):
        from pydantic_ai.exceptions import UnexpectedModelBehavior

        with self.assertRaisesRegex(
            UnexpectedModelBehavior,
            "extract failed.*Assertion.*numeric normalization changes value",
        ):
            await self.extract_value("165 million", "165", "guests")


class DirectClaimInstructions(unittest.TestCase):
    def test_selection_extraction_and_audit_share_direct_claim_policy(self):
        from data_platform.digest.structured.prompts import compose

        for stage in ("select", "extract", "one_pass", "audit"):
            prompt = compose(stage)
            self.assertIn("Do not introduce generic wrappers", prompt)
            self.assertIn("extracting a claim does not endorse its truth", prompt)
            self.assertIn("Preserve explicit, meaningful attribution", prompt)
            self.assertIn("Exclude subjective evaluation", prompt)


class NormalizationEvidenceAlignment(unittest.IsolatedAsyncioTestCase):
    async def test_unique_exact_quote_recovers_without_retry(self):
        calls = []

        def respond(payload, schema):
            calls.append(schema["properties"])
            output = fixture(payload, schema)
            if "assertions" in output:
                output["assertions"][0]["values"] = [
                    {
                        "original": "165 million",
                        "normalized": "165000000",
                        "kind": "number",
                        "normalization_evidence": [
                            {"start": 0, "end": 11, "text": "165 million"}
                        ],
                    }
                ]
            return output

        source = "Acme reported 165 million guests."
        result = await extract_structured_claims(
            prepare_document(source),
            analysis_model=model(respond),
            extraction_model=model(respond),
        )
        value = result.assertions[0].values[0]
        span = value.normalization_evidence[0]
        self.assertEqual(source[span.start : span.end], span.text)
        self.assertEqual(span.start, source.index("165 million"))
        self.assertIn("offsets repaired", value.normalization_note)
        self.assertEqual(len(calls), 2)

    def test_ambiguous_missing_and_outside_quotes_are_rejected(self):
        from data_platform.digest.structured.runtime import align_exact_spans

        source = "450 venues; 450 guests. Elsewhere 165."
        allowed = [Span(start=0, end=22, text=source[:22])]
        for text in ("450", "451", "165"):
            with (
                self.subTest(text=text),
                self.assertRaisesRegex(
                    ValueError, "normalization_evidence.*exact matches"
                ),
            ):
                align_exact_spans(
                    [Span(start=1, end=1 + len(text), text=text)],
                    source,
                    allowed,
                    field="normalization_evidence",
                )
        correct = Span(start=0, end=3, text="450")
        spans, repaired = align_exact_spans([correct], source, allowed)
        self.assertEqual(spans, [correct])
        self.assertFalse(repaired)


class ExtractionIdContracts(unittest.IsolatedAsyncioTestCase):
    async def test_target_exclusion_cannot_be_returned_as_element_exclusion(self):
        calls = 0

        def select(payload, schema):
            output = fixture(payload, schema)
            excluded = output["elements"].pop()
            output["elements"][0]["id"] = "e17"
            output["excluded_targets"] = [
                {"id": excluded["target_id"], "reason": "Subjective"}
            ]
            return output

        def extract(payload, schema):
            nonlocal calls
            calls += 1
            self.assertEqual(payload["allowed_element_ids"], ["e17"])
            self.assertNotIn("excluded_targets", payload["selection"])
            defs = schema["$defs"]
            id_schema = defs["SelectedExclusion"]["properties"]["id"]
            self.assertEqual(id_schema.get("const") or id_schema.get("enum"), "e17")
            output = fixture(payload, schema)
            if calls == 1:
                # Reproduce the saved notebook error; schema validation must retry.
                output["excluded_elements"] = [{"id": "t1", "reason": "Subjective"}]
            return output

        result = await extract_structured_claims(
            prepare_document("Acme operates sites.\n\nAn extraordinary company."),
            analysis_model=model(select),
            extraction_model=model(extract),
        )
        self.assertEqual(calls, 2)
        self.assertEqual(len(result.assertions), 1)
        self.assertEqual(result.selections[0].excluded_targets[0].id, "t1")
        self.assertEqual(result.excluded_elements, [])

    async def test_all_targets_excluded_skips_extraction(self):
        def select(payload, schema):
            return {
                "elements": [],
                "excluded_targets": [
                    {"id": t["id"], "reason": "Subjective"} for t in payload["targets"]
                ],
            }

        def unexpected(*args):
            raise AssertionError("No selected elements to extract")

        result = await extract_structured_claims(
            prepare_document("An extraordinary company."),
            analysis_model=model(select),
            extraction_model=model(unexpected),
            audit=True,
        )
        self.assertEqual(result.assertions, [])
        self.assertEqual([r.stage for r in result.runs], ["select"])


class CompactComparison(unittest.IsolatedAsyncioTestCase):
    async def test_verdicts_require_only_pair_ids_and_type(self):
        doc = prepare_document("Acme earns 10.")
        extracted = await extract_one_pass(doc, model=model(fixture))
        index = await build_evidence_index(
            [doc], [extracted], embedding_model=Embeddings()
        )
        expected = {"assertion_id", "evidence_id", "verdict", "conflict_type"}
        for verdict, conflict_type in [
            ("conflict", "value"),
            ("no_conflict", None),
            ("uncertain", None),
        ]:
            with self.subTest(verdict=verdict):

                def respond(
                    payload, schema, verdict=verdict, conflict_type=conflict_type
                ):
                    self.assertEqual(
                        set(schema["$defs"]["PairDecision"]["properties"]), expected
                    )
                    return {
                        "decisions": [
                            {
                                "assertion_id": pair["claim"]["id"],
                                "evidence_id": pair["evidence"]["id"],
                                "verdict": verdict,
                                "conflict_type": conflict_type,
                            }
                            for pair in payload["pairs"]
                        ]
                    }

                result = await compare_claims(
                    extracted.assertions, index.evidence[:1], model=model(respond)
                )
                self.assertEqual(result.decisions[0].verdict, verdict)
                self.assertEqual(set(result.decisions[0].model_dump()), expected)

    async def test_conflict_without_type_still_retries(self):
        doc = prepare_document("Acme earns 10.")
        extracted = await extract_one_pass(doc, model=model(fixture))
        index = await build_evidence_index(
            [doc], [extracted], embedding_model=Embeddings()
        )
        calls = 0

        def respond(payload, schema):
            nonlocal calls
            calls += 1
            output = fixture(payload, schema)
            if calls == 1:
                output["decisions"][0]["conflict_type"] = None
            return output

        result = await compare_claims(
            extracted.assertions, index.evidence[:1], model=model(respond)
        )
        self.assertEqual(calls, 2)
        self.assertEqual(result.decisions[0].conflict_type, "value")
