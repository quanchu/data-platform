"""Exercise Jev's real schema compiler with injected decisions, without networking."""

import unittest
from unittest.mock import patch

from pydantic_ai.models.decision import ChoiceAnswer, DecisionResponse
from pydantic_ai.models.typesafe import TypeSafeModel
from pydantic_ai.providers.typesafe import TypeSafeProvider

from data_platform.digest.structured import compare_claims
from data_platform.digest.structured.comparison import PairCategory
from data_platform.digest.structured.models import Assertion, Config, Evidence, Span
from data_platform.digest.structured.runtime import InputBudgetError, check_budget


class JevComparison(unittest.IsolatedAsyncioTestCase):
    def inputs(self, count=8):
        span = Span(start=0, end=14, text="Acme earns 10.")
        claim = Assertion(
            id="a0",
            element_ids=["e0"],
            text=span.text,
            predicate="earns",
            arguments={"subject": "Acme", "value": "10"},
            evidence=[span],
        )
        candidates = [
            Evidence(
                id=f"r{i}",
                document_id="d0",
                kind="section",
                text=span.text,
                spans=[span],
            )
            for i in range(count)
        ]
        model = TypeSafeModel(
            "jev-latest", provider=TypeSafeProvider(api_key="fixture")
        )
        return claim, candidates, model

    async def test_all_categories_through_real_typesafe_adapter(self):
        from typing import get_args

        categories = get_args(PairCategory)
        claim, candidates, model = self.inputs(len(categories))
        seen = []

        async def decide(request, settings):
            answers = {}
            for key, question in request.questions.items():
                self.assertEqual(question.type, "choice")
                self.assertEqual(set(question.criteria), set(categories))
                category = categories[len(seen)]
                seen.append(category)
                answers[key] = ChoiceAnswer(
                    choice=category,
                    confidence=1.0,
                    probabilities={c: float(c == category) for c in categories},
                )
            return DecisionResponse(answers=answers, model_name="jev-fixture")

        with patch.object(model, "decide", decide):
            result = await compare_claims(
                [claim], candidates, model=model, config=Config(batch_size=3)
            )
        self.assertEqual(
            [d.evidence_id for d in result.decisions], [e.id for e in candidates]
        )
        self.assertEqual(
            [d.verdict for d in result.decisions],
            ["no_conflict", "uncertain"] + ["conflict"] * 6,
        )
        self.assertEqual(
            [d.conflict_type for d in result.decisions],
            [None, None, "value", "date", "entity", "negation", "modality", "other"],
        )
        self.assertEqual([r.stage for r in result.runs], ["compare_decisions"] * 3)
        self.assertTrue(
            all(
                set(d.model_dump())
                == {"assertion_id", "evidence_id", "verdict", "conflict_type"}
                for d in result.decisions
            )
        )

    async def test_budget_splitting_and_string_model_routing(self):
        claim, candidates, _ = self.inputs(3)
        requests = []

        async def decide(self, request, settings):
            requests.append(request)
            return DecisionResponse(
                answers={
                    key: ChoiceAnswer(
                        choice="no_conflict",
                        confidence=1.0,
                        probabilities={
                            c: float(c == "no_conflict") for c in question.criteria
                        },
                    )
                    for key, question in request.questions.items()
                },
                model_name="jev-fixture",
            )

        def budget(stage, payload, schema, config):
            if len(payload["pairs"]) > 1:
                raise InputBudgetError("split")
            return check_budget(stage, payload, schema, config)

        with (
            patch.dict("os.environ", {"TYPESAFE_API_KEY": "fixture"}),
            patch.object(TypeSafeModel, "decide", decide),
            patch(
                "data_platform.digest.structured.comparison.check_budget",
                side_effect=budget,
            ),
        ):
            result = await compare_claims(
                [claim], candidates, model="typesafe:jev-latest"
            )
        self.assertEqual(len(requests), 3)
        self.assertEqual([d.evidence_id for d in result.decisions], ["r0", "r1", "r2"])

    async def test_failures_and_no_call_shortcuts(self):
        claim, candidates, model = self.inputs(1)

        async def fail(*args):
            raise RuntimeError("Jev unavailable")

        with patch.object(model, "decide", fail):
            with self.assertRaisesRegex(RuntimeError, "Jev unavailable"):
                await compare_claims([claim], candidates, model=model)
            missing = await compare_claims([claim], [], model=model)
            self.assertEqual(missing.missing_candidates, ["a0"])
            exact = await compare_claims(
                [claim],
                [candidates[0].model_copy(update={"assertion": claim})],
                model=model,
            )
            self.assertEqual(exact.decisions[0].verdict, "no_conflict")
            self.assertFalse(exact.runs)
