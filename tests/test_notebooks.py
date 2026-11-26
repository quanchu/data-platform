"""Task notebooks run independently and communicate through explicit JSON."""

import ast
import contextlib
import inspect
import io
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nbformat
from pydantic_ai import Agent

ROOT = Path(__file__).resolve().parents[1]


async def run_notebook(path, root, live=False, export=False):
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    namespace = {}
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        # Execute cell sources independently of outputs saved by a local user.
        source = cell.source
        for setting, value in {
            "run_live": live,
            "save_output": export,
            "overwrite": False,
        }.items():
            source = re.sub(
                rf"(?m)^{setting} = (?:True|False)\b", f"{setting} = {value}", source
            )
        with patch.object(sys, "path", [str(ROOT / "notebooks"), *sys.path]):
            result = eval(
                compile(
                    source,
                    f"{path}:{index}",
                    "exec",
                    flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT,
                ),
                namespace,
            )
            if inspect.isawaitable(result):
                await result
        if "project_root = " in source:
            namespace["project_root"] = root
            namespace["display"] = lambda *args: None
    return namespace


class NotebookTests(unittest.IsolatedAsyncioTestCase):
    async def test_offline_all_notebooks(self):
        paths = sorted((ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(len(paths), 7)
        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(Agent, "run", side_effect=AssertionError("live call")),
        ):
            root = Path(folder)
            for path in paths:
                namespace = await run_notebook(path, root)
                self.assertTrue(len(namespace["review_df"].columns))
            self.assertEqual(list(root.rglob("*.json")), [])

    async def test_file_handoff_chain(self):
        from support import Embeddings
        from test_structured import fixture, model

        from data_platform.digest import structured as api

        def respond(payload, schema):
            if "candidates" in payload:
                return {
                    "decisions": [
                        c["text"].strip().startswith("ABOUT")
                        for c in payload["candidates"]
                    ]
                }
            if "blocks" in payload:
                return {
                    "groups": [
                        {"block_ids": [b["id"]], "reason": "source"}
                        for b in payload["blocks"]
                    ]
                }
            if "sections" in payload and "frames" in schema["properties"]:
                return {
                    "frames": [
                        {"section_id": s["id"], "review_reason": "Review"}
                        for s in payload["sections"]
                    ]
                }
            if "questions" in payload:
                return {key: "supported" for key in payload["questions"]}
            return fixture(payload, schema)

        configured = model(respond)
        names = [
            "segment_document",
            "generate_document_headings",
            "extract_structured_claims",
            "build_evidence_index",
            "compare_claims",
        ]
        originals = {name: getattr(api, name) for name in names}

        def wrapper(name):
            async def run(*args, **kwargs):
                if name == "extract_structured_claims":
                    kwargs.update(
                        analysis_model=configured,
                        extraction_model=configured,
                        audit_model=configured,
                        audit_explanation_model=configured,
                    )
                elif name == "build_evidence_index":
                    kwargs["embedding_model"] = Embeddings()
                else:
                    kwargs["model"] = configured
                    if name == "segment_document":
                        kwargs["heading_model"] = configured
                return await originals[name](*args, **kwargs)

            return run

        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.ExitStack() as stack,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            stack.enter_context(patch.dict(os.environ, {"TYPESAFE_API_KEY": "fixture"}))
            root = Path(folder)
            (root / ".data").mkdir()
            (root / ".data/article-en-01.md").write_text(
                "# Report\n\nABOUT ACME\n\nAcme reported revenue of 10.\n"
            )
            for name in names:
                stack.enter_context(patch.object(api, name, side_effect=wrapper(name)))
            for path in sorted((ROOT / "notebooks").glob("0[1-5]*.ipynb")):
                namespace = await run_notebook(path, root, live=True, export=True)
                self.assertTrue(namespace["output_path"].exists())
            with self.assertRaises(FileExistsError):
                await run_notebook(
                    ROOT / "notebooks/05_comparison.ipynb", root, live=True, export=True
                )

    async def test_claimify_notebook_live_with_injected_providers(self):
        from support import models

        from data_platform.digest import claimify

        decision, generation, calls = models()
        original = claimify.extract_claims

        async def extract(*args, **kwargs):
            self.assertEqual(kwargs["max_concurrency"], 20)
            self.assertEqual(kwargs["decision_model"], "typesafe:jev-latest")
            self.assertEqual(kwargs["generation_model"], "openai:gpt-6-luna")
            kwargs.update(decision_model=decision, generation_model=generation)
            return await original(*args, **kwargs)

        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.redirect_stdout(io.StringIO()),
            patch.dict(
                os.environ, {"TYPESAFE_API_KEY": "fixture", "OPENAI_API_KEY": "fixture"}
            ),
            patch.object(claimify, "extract_claims", side_effect=extract),
        ):
            root = Path(folder)
            sample = root / ".data/segmented/article-en-01.md"
            sample.parent.mkdir(parents=True)
            sample.write_text("# Report\n\n## Results\n\nAcme operates two sites.\n")
            path = ROOT / "notebooks/07_claimify.ipynb"
            namespace = await run_notebook(path, root, live=True, export=True)
            loaded = claimify.ExtractionResult.model_validate_json(
                namespace["output_path"].read_text()
            )
            self.assertEqual(len(loaded.claims), 1)
            self.assertEqual(len(namespace["review_df"]), 1)
            self.assertEqual(namespace["sentence_df"].iloc[0]["status"], "extracted")
            self.assertEqual(len(namespace["stage_df"]), 5)
            self.assertFalse(namespace["task_timer"].show_stages)
            self.assertTrue(calls)
            with self.assertRaises(FileExistsError):
                await run_notebook(path, root, live=True, export=True)


class TimerTests(unittest.IsolatedAsyncioTestCase):
    async def test_ticks_and_records_stages(self):
        import asyncio
        from unittest.mock import Mock

        with patch.object(sys, "path", [str(ROOT / "notebooks"), *sys.path]):
            from utils import live_timer
        from data_platform.digest._events import emit

        handle = Mock()
        with patch("IPython.display.display", return_value=handle):
            async with live_timer("Extraction", interval=0.01) as timer:
                emit("select", status="running", call_id="test")
                await asyncio.sleep(0.035)
                emit("select", status="retrying", call_id="test")
                emit(
                    "select", status="completed", call_id="test", latency_seconds=0.035
                )
        self.assertEqual(timer.status, "completed")
        self.assertGreater(timer.elapsed_seconds, 0)
        self.assertEqual(timer.validation_retries, 1)
        self.assertEqual(timer.stages["test"]["status"], "completed")
        self.assertGreater(handle.update.call_count, 1)
        self.assertTrue(timer._ticker.done())

    async def test_failure_and_cancellation_preserve_errors(self):
        import asyncio
        from unittest.mock import Mock

        with patch.object(sys, "path", [str(ROOT / "notebooks"), *sys.path]):
            from utils import live_timer
        for error, status in [
            (RuntimeError("failed"), "failed"),
            (asyncio.CancelledError(), "cancelled"),
        ]:
            with patch("IPython.display.display", return_value=Mock()):
                timer = live_timer("Extraction")
                with self.assertRaises(type(error)):
                    async with timer:
                        raise error
                self.assertEqual(timer.status, status)
                self.assertTrue(timer._ticker.done())
