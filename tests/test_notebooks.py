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
        self.assertEqual(len(paths), 2)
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
            path = ROOT / "notebooks/02_claimify.ipynb"
            namespace = await run_notebook(path, root, live=True, export=True)
            loaded = claimify.ExtractionResult.model_validate_json(
                namespace["output_path"].read_text()
            )
            self.assertEqual(len(loaded.claims), 1)
            self.assertEqual(len(namespace["review_df"]), 1)
            self.assertEqual(namespace["sentence_df"].iloc[0]["status"], "extracted")
            self.assertEqual(len(namespace["stage_df"]), 5)
            self.assertTrue(calls)
            with self.assertRaises(FileExistsError):
                await run_notebook(path, root, live=True, export=True)


class TimerTests(unittest.IsolatedAsyncioTestCase):
    async def test_ticks_and_records_elapsed_time(self):
        import asyncio
        from unittest.mock import Mock

        with patch.object(sys, "path", [str(ROOT / "notebooks"), *sys.path]):
            from utils import live_timer

        handle = Mock()
        with patch("IPython.display.display", return_value=handle):
            async with live_timer("Extraction", interval=0.01) as timer:
                await asyncio.sleep(0.035)
        self.assertEqual(timer.status, "completed")
        self.assertGreater(timer.elapsed_seconds, 0)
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
