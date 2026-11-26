"""Decision audits preserve claims and explain exactly the flagged IDs."""

import unittest
from unittest.mock import patch

from test_structured import fixture, model

from data_platform.digest.structured import (
    extract_structured_claims,
    prepare_document,
)
from data_platform.digest.structured.audit import decision_schema
from data_platform.digest.structured.models import AuditItem
from data_platform.digest.structured.runtime import InputBudgetError, check_budget


class DecisionAudits(unittest.IsolatedAsyncioTestCase):
    async def extract(self, **kwargs):
        return await extract_structured_claims(
            prepare_document("Acme may open two sites.\n\nThe CEO expects growth."),
            analysis_model=model(fixture),
            extraction_model=model(fixture),
            **kwargs,
        )

    async def test_decisions_and_flagged_only_explanations(self):
        baseline = await self.extract()
        for categories in (
            ["supported", "supported"],
            ["supported", "lost_qualification"],
            ["uncertain", "supported"],
            ["changed_attribution", "invented_source_wrapper"],
            ["unsupported", "subjective_content"],
        ):
            with self.subTest(categories=categories):
                explained = []

                def decide(payload, schema, categories=categories):
                    self.assertEqual(
                        payload["assertions"],
                        [a.model_dump(mode="json") for a in baseline.assertions],
                    )
                    self.assertIn("targets", payload)
                    self.assertEqual(set(schema["required"]), set(payload["questions"]))
                    for field in schema["properties"].values():
                        self.assertEqual(field["type"], "string")
                        self.assertEqual(len(field["enum"]), 7)
                    return {
                        k: categories[int(id[1:])]
                        for k, id in payload["questions"].items()
                    }

                def explain(payload, schema, explained=explained):
                    ids = [a["id"] for a in payload["assertions"]]
                    explained.extend(ids)
                    self.assertTrue(
                        all(
                            d["issue_category"] != "supported"
                            for d in payload["decisions"]
                        )
                    )
                    return {
                        "items": [
                            {
                                "assertion_id": id,
                                "reason": "Qualification needs review.",
                            }
                            for id in ids
                        ]
                    }

                result = await self.extract(
                    audit=True,
                    audit_model=model(decide),
                    audit_explanation_model=model(explain),
                )
                self.assertEqual(result.assertions, baseline.assertions)
                self.assertEqual([a.issue_category for a in result.audits], categories)
                self.assertEqual(
                    explained,
                    [f"a{i}" for i, c in enumerate(categories) if c != "supported"],
                )
                self.assertEqual(
                    [a.supported for a in result.audits],
                    [c == "supported" for c in categories],
                )
                stages = [r.stage for r in result.runs]
                self.assertEqual(
                    stages,
                    ["select", "extract", "audit_decisions"]
                    + (["audit_explanations"] if explained else []),
                )
                self.assertTrue(
                    all(r.usage and r.latency_seconds >= 0 for r in result.runs)
                )

    async def test_budget_splits_both_stages_and_preserves_coverage(self):
        calls = []

        def budget(stage, payload, schema, config):
            if len(payload["assertions"]) > 1:
                raise InputBudgetError("split fixture")
            check_budget(stage, payload, schema, config)

        def decide(payload, schema):
            calls.append(("decision", list(payload["questions"].values())))
            return {key: "uncertain" for key in payload["questions"]}

        def explain(payload, schema):
            ids = [a["id"] for a in payload["assertions"]]
            calls.append(("explanation", ids))
            return {
                "items": [
                    {
                        "assertion_id": id,
                        "reason": "Ambiguous evidence requires review.",
                    }
                    for id in ids
                ]
            }

        with patch(
            "data_platform.digest.structured.audit.check_budget", side_effect=budget
        ):
            result = await self.extract(
                audit=True,
                audit_model=model(decide),
                audit_explanation_model=model(explain),
            )
        self.assertEqual(
            calls,
            [
                ("decision", ["a0"]),
                ("decision", ["a1"]),
                ("explanation", ["a0"]),
                ("explanation", ["a1"]),
            ],
        )
        self.assertEqual(
            [a.assertion_id for a in result.audits], [a.id for a in result.assertions]
        )

    async def test_failures_visible_and_audit_false_skips(self):
        def fail(*args):
            raise RuntimeError("provider unavailable")

        result = await self.extract(
            audit=False, audit_model=model(fail), audit_explanation_model=model(fail)
        )
        self.assertFalse(result.audits)
        with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
            await self.extract(audit=True, audit_model=model(fail))
        with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
            await self.extract(
                audit=True,
                audit_model=model(
                    lambda p, s: {k: "unsupported" for k in p["questions"]}
                ),
                audit_explanation_model=model(fail),
            )
        with (
            patch(
                "data_platform.digest.structured.audit.check_budget",
                side_effect=InputBudgetError("too large"),
            ),
            self.assertRaises(InputBudgetError),
        ):
            await self.extract(audit=True, audit_model=model(fail))

    async def test_explanation_ids_validated_and_legacy_json_loads(self):
        from pydantic_ai.exceptions import UnexpectedModelBehavior

        with self.assertRaises(UnexpectedModelBehavior):
            await self.extract(
                audit=True,
                audit_model=model(
                    lambda p, s: {k: "unsupported" for k in p["questions"]}
                ),
                audit_explanation_model=model(
                    lambda p, s: {
                        "items": [{"assertion_id": "invented", "reason": "Wrong ID"}]
                    }
                ),
            )
        legacy = AuditItem.model_validate(
            {"assertion_id": "a0", "supported": True, "reason": "OK"}
        )
        self.assertIsNone(legacy.issue_category)
        result = await self.extract(audit=True)
        self.assertEqual([r.stage for r in result.runs], ["select", "extract", "audit"])

    async def test_real_typesafe_question_compilation(self):
        # Exercise the actual adapter without network access, beyond schema inspection.
        from pydantic_ai import Agent
        from pydantic_ai.models.decision import ChoiceAnswer, DecisionResponse
        from pydantic_ai.models.typesafe import TypeSafeModel

        baseline = await self.extract()
        schema, mapping = decision_schema(baseline.assertions)
        captured = []

        async def decide(self, request, model_settings):
            captured.append(request)
            return DecisionResponse(
                model_name="jev-latest",
                answers={
                    key: ChoiceAnswer(
                        choice="supported",
                        confidence=1.0,
                        probabilities={
                            option: float(option == "supported")
                            for option in question.criteria
                        },
                    )
                    for key, question in request.questions.items()
                },
            )

        with (
            patch.dict("os.environ", {"TYPESAFE_API_KEY": "fixture"}),
            patch.object(TypeSafeModel, "decide", decide),
        ):
            output = await Agent("typesafe:jev-latest", output_type=schema).run(
                "Original claims and context"
            )
        self.assertEqual(
            output.output.model_dump(), {key: "supported" for key in mapping}
        )
        self.assertEqual(len(captured), 1)
