"""Live demo contracts with injected models and no external requests."""

import asyncio
import importlib.util
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from support import models

from data_platform.demo.models import RunRequest
from data_platform.demo.runs import RunManager, blocking_call
from data_platform.demo.tasks import Tasks
from data_platform.digest._events import emit

SOURCE = "# Report\n\n## Results\n\n😀 Acme plans two factories.\n"


class RunTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_events_keep_context_and_order(self):
        async def execute(request):
            async def child(index):
                await asyncio.sleep(0)
                emit("child", spans=[(index, index + 1)], index=index)

            await asyncio.gather(*(child(i) for i in range(3)))
            return {"done": True}

        manager = RunManager(execute)
        run = manager.start(RunRequest(task="segmentation", source=SOURCE))
        with self.assertRaises(RuntimeError):
            manager.start(run.request)
        await run.worker
        self.assertEqual(run.status, "completed")
        self.assertEqual([event["sequence"] for event in run.events], list(range(5)))
        self.assertTrue(
            all(event["document_id"] == run.document_id for event in run.events)
        )
        self.assertEqual(
            [e["data"]["index"] for e in run.events if e["stage"] == "child"], [0, 1, 2]
        )
        emit("outside")
        self.assertEqual(len(run.events), 5)

    async def test_cancellation_waits_for_local_inference(self):
        started, release = threading.Event(), threading.Event()

        def inference():
            started.set()
            release.wait(timeout=5)
            emit("inference_finished")

        async def execute(request):
            await blocking_call(inference)
            return {}

        manager = RunManager(execute)
        run = manager.start(RunRequest(task="segmentation", source=SOURCE))
        self.addCleanup(release.set)
        await asyncio.to_thread(started.wait, 2)
        cancelling = asyncio.create_task(manager.cancel(run))
        await asyncio.sleep(0.01)
        self.assertEqual(run.status, "cancelling")
        with self.assertRaises(RuntimeError):
            manager.start(run.request)
        release.set()
        await cancelling
        self.assertEqual(run.status, "cancelled")
        self.assertEqual(run.events[-1]["status"], "cancelled")

    async def test_immediate_cancel_and_error_releases_slot(self):
        async def execute(request):
            raise ValueError("fixture failure")

        manager = RunManager(execute)
        run = manager.start(RunRequest(task="segmentation", source=SOURCE))
        await manager.cancel(run)
        self.assertEqual(run.status, "cancelled")
        failed = manager.start(run.request)
        await failed.worker
        self.assertEqual(failed.status, "failed")
        self.assertEqual(failed.error, "fixture failure")

    async def test_real_claimify_adapter(self):
        from data_platform.digest import claimify

        tasks = Tasks()
        manager = RunManager(tasks)
        original = claimify.extract_claims
        decision, generation, _ = models()

        async def fixture(source, **kwargs):
            return await original(
                source, decision_model=decision, generation_model=generation
            )

        with patch.object(claimify, "extract_claims", side_effect=fixture):
            run = manager.start(RunRequest(task="claimify", source=SOURCE))
            await run.worker
        self.assertEqual(run.status, "completed", run.error)
        self.assertTrue(run.result["claims"])
        self.assertIn("coverage", [e["stage"] for e in run.events])
        for event in run.events:
            for span in event["spans"]:
                self.assertLessEqual(span["end"], len(SOURCE))


@unittest.skipUnless(
    importlib.util.find_spec("fastapi"), "Install the demo extra for HTTP tests"
)
class HTTPTests(unittest.TestCase):
    def test_live_segmentation_stream_and_validation(self):
        from fastapi.testclient import TestClient

        from data_platform.demo.app import create_app

        with (
            tempfile.TemporaryDirectory() as directory,
            TestClient(create_app(data_root=Path(directory))) as client,
        ):
            self.assertEqual(client.get("/").status_code, 200)
            self.assertIn("Make the article useful", client.get("/").text)
            examples = client.get("/api/examples").json()
            source = next(e["source"] for e in examples if e["name"] == "list-aware.md")
            response = client.post(
                "/api/runs", json={"task": "segmentation", "source": source}
            )
            self.assertEqual(response.status_code, 201, response.text)
            run_id = response.json()["id"]
            stream = client.get(f"/api/runs/{run_id}/events")
            events = [
                json.loads(line[6:])
                for line in stream.text.splitlines()
                if line.startswith("data: ")
            ]
            self.assertEqual(events[-1]["status"], "completed")
            self.assertIn("markdown_structure", [e["stage"] for e in events])
            result = client.get(f"/api/runs/{run_id}").json()["result"]
            self.assertEqual("".join(s["text"] for s in result["sections"]), source)
            self.assertEqual(
                len([s for s in result["sections"] if s["kind"] == "list"]), 1
            )
            resumed = client.get(
                f"/api/runs/{run_id}/events",
                headers={"Last-Event-ID": str(events[-2]["sequence"])},
            )
            self.assertEqual(resumed.text.count("data: "), 1)
            self.assertEqual(
                client.post(
                    "/api/runs", json={"task": "claimify", "source": "No headings"}
                ).status_code,
                422,
            )
            self.assertEqual(
                client.post(
                    "/api/runs", json={"task": "claim_store", "source": SOURCE}
                ).status_code,
                422,
            )
            self.assertEqual(
                client.post(
                    "/api/runs",
                    json={"task": "segmentation", "source": source},
                    headers={"Origin": "https://example.com"},
                ).status_code,
                403,
            )
            self.assertEqual(client.get("/api/runs/missing").status_code, 404)

    def test_failure_is_streamed_and_results_remain_available(self):
        from fastapi.testclient import TestClient

        from data_platform.demo.app import create_app

        async def fail(request):
            emit("selection", status="running", spans=[(0, 1)])
            raise ValueError("fixture failure")

        with TestClient(create_app(executor=fail)) as client:
            run_id = client.post(
                "/api/runs", json={"task": "segmentation", "source": SOURCE}
            ).json()["id"]
            events = client.get(f"/api/runs/{run_id}/events").text
            self.assertIn('"status": "failed"', events)
            self.assertEqual(
                client.get(f"/api/runs/{run_id}").json()["error"], "fixture failure"
            )


class DemoFileTests(unittest.TestCase):
    def test_documents_and_explicit_save(self):
        from fastapi.testclient import TestClient

        from data_platform.demo.app import create_app
        from data_platform.demo.runs import Run

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            root.mkdir()
            article = root / "article.md"
            article.write_text(SOURCE, encoding="utf-8")
            outside = Path(directory) / "outside.md"
            outside.write_text("private", encoding="utf-8")
            (root / "escape.md").symlink_to(outside)
            app = create_app(data_root=root)
            run = Run(
                RunRequest(task="segmentation", source=SOURCE),
                status="completed",
                result={"markdown": SOURCE, "sections": []},
            )
            app.state.manager.runs[run.id] = run
            with TestClient(app) as client:
                self.assertEqual(
                    client.get("/api/documents").json(), [{"name": "article.md"}]
                )
                self.assertEqual(
                    client.get(
                        "/api/documents/content", params={"path": "article.md"}
                    ).json()["source"],
                    SOURCE,
                )
                for name in ("../outside.md", "escape.md"):
                    self.assertEqual(
                        client.get(
                            "/api/documents/content", params={"path": name}
                        ).status_code,
                        422,
                    )
                self.assertFalse((root / "demo-results").exists())
                response = client.post(f"/api/runs/{run.id}/save")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(
                    client.post(f"/api/runs/{run.id}/save").json(), response.json()
                )
                custom = Path(directory) / "custom-results"
                alternate = client.post(
                    f"/api/runs/{run.id}/save", json={"directory": str(custom)}
                )
                self.assertEqual(alternate.status_code, 200)
                self.assertEqual((custom / run.id / "result.md").read_text(), SOURCE)
                self.assertTrue(
                    all(
                        Path(name).is_relative_to(custom.resolve())
                        for name in alternate.json()["files"]
                    )
                )
                self.assertEqual(
                    client.post(
                        f"/api/runs/{run.id}/save", json={"directory": "  "}
                    ).json(),
                    response.json(),
                )
                saved = root / "demo-results" / run.id
                self.assertEqual((saved / "result.md").read_text(), SOURCE)
                payload = json.loads((saved / "run.json").read_text())
                self.assertEqual(payload["settings"]["max_concurrency"], 20)
                self.assertEqual(payload["source"], SOURCE)
                self.assertEqual(article.read_text(), SOURCE)
                self.assertEqual(
                    client.get("/api/documents").json(), [{"name": "article.md"}]
                )
                run.status = "running"
                self.assertEqual(
                    client.post(f"/api/runs/{run.id}/save").status_code, 409
                )


class MarkdownPreviewTests(unittest.TestCase):
    def test_rendered_structure_and_inert_untrusted_content(self):
        from data_platform.demo.markdown import render_preview

        html = render_preview(
            "# Report\n\n- **First**\n- Second\n\n<script>alert(1)</script>\n\n[bad](javascript:alert(1))\n\n![alt](https://example.com/tracker.png)"
        )
        self.assertIn("<h1>Report</h1>", html)
        self.assertIn("<ul>", html)
        self.assertIn("<strong>First</strong>", html)
        self.assertNotIn("<script>", html)
        self.assertNotIn("<img", html)
        self.assertNotIn('href="javascript:', html)
        self.assertIn("default-src 'none'", html)

    def test_preview_endpoint(self):
        from fastapi.testclient import TestClient

        from data_platform.demo.app import create_app

        with TestClient(create_app()) as client:
            response = client.post(
                "/api/preview", json={"task": "segmentation", "source": "# Hello"}
            )
            self.assertEqual(response.status_code, 200)
            self.assertIn("<h1>Hello</h1>", response.json()["html"])


class SegmentationHandoffTests(unittest.TestCase):
    def test_publication_metadata_preserves_sentence_offsets(self):
        from data_platform.digest.source import parse_document

        source = "# Report\nPublished date 28-10-2026\n\n## Results\n\nAcme plans two factories.\n"
        document = parse_document(source)
        sentence = document.sections[0].sentences[0]
        self.assertEqual(source[sentence.start : sentence.end], sentence.text)
        self.assertEqual(sentence.text, "Acme plans two factories.")
        with self.assertRaisesRegex(ValueError, "Body content"):
            parse_document(
                source.replace("Published date 28-10-2026", "Acme hired 200 people.")
            )


class SavedRunRecoveryTests(unittest.TestCase):
    def test_saved_run_survives_server_restart(self):
        from fastapi.testclient import TestClient

        from data_platform.demo.app import create_app
        from data_platform.demo.files import DemoFiles
        from data_platform.demo.runs import Run

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = Run(
                RunRequest(task="segmentation", source=SOURCE),
                status="completed",
                result={"markdown": SOURCE},
            )
            run.append({"stage": "run", "status": "completed", "data": {}, "spans": []})
            DemoFiles(root).save(run)
            with TestClient(create_app(data_root=root)) as client:
                self.assertEqual(
                    client.get(f"/api/runs/{run.id}").json()["result"], run.result
                )
                self.assertIn(
                    '"status": "completed"',
                    client.get(f"/api/runs/{run.id}/events").text,
                )
                self.assertEqual(client.get("/").headers["cache-control"], "no-store")
            self.assertIsNone(DemoFiles(root).load_run("../run"))
