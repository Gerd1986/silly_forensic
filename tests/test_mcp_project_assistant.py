"""Drive the complete project pipeline over the real stdio client and packaged Windows server."""

import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import numpy as np
import tifffile


class AssistantMCPTests(unittest.TestCase):
    def test_project_assistant_start_and_reconnect(self):
        async def run(d):
            source = d / "sources"
            projects = d / "projects"
            image = cv2.GaussianBlur(
                np.random.default_rng(42).integers(10000, 54000, size=(320, 384), dtype=np.uint16),
                (0, 0),
                1.5,
            )
            for i, name in enumerate(("poly", "m1", "M2", "Metal 3")):
                layer = source / name
                layer.mkdir(parents=True)
                for col in range(2):
                    x = 152 * col
                    tifffile.imwrite(
                        layer / f"Tile_0-{col}.tif", np.roll(image, 4 * i, axis=1)[:, x : x + 232]
                    )
            executable = os.environ.get("SILICONRE_TEST_MCP_EXECUTABLE")
            env = dict(
                os.environ,
                SILICONRE_SOURCE_ROOTS=str(source),
                SILICONRE_PROJECT_ROOTS=str(projects),
            )
            env.pop("SILICONRE_PROJECT", None)
            params = StdioServerParameters(
                command=executable or sys.executable,
                args=[]
                if executable
                else [str(Path(__file__).resolve().parents[1] / "siliconre" / "mcp_server.py")],
                env=env,
            )

            async def call(tool, **kw):
                result = await client.call_tool(tool, kw)
                self.assertFalse(result.isError, str(result.content)[:600])
                v = result.structuredContent
                if v is not None:
                    return v["result"] if set(v) == {"result"} else v
                return json.loads(result.content[0].text)

            async with stdio_client(params) as streams, ClientSession(*streams) as client:
                await client.initialize()
                meta = {tool.name: tool for tool in (await client.list_tools()).tools}
                self.assertTrue(meta["preview_project_assistant"].annotations.readOnlyHint)
                self.assertFalse(meta["start_project_assistant"].annotations.readOnlyHint)
                self.assertTrue(meta["get_project_assistant"].annotations.readOnlyHint)
                plan = await call("preview_project_assistant")
                self.assertFalse(projects.exists())
                self.assertEqual([e["layer"] for e in plan["layers"]], ["Poly", "M1", "M2", "M3"])
                prior = await call("create_project", name="Prior")
                start = await call("start_project_assistant", name="Sample")
                self.assertEqual(Path(start["project"]), projects / "Sample")
                self.assertEqual((await call("get_active_project"))["project"], start["project"])
                self.assertEqual(list((projects / "Prior").glob("reports/*")), [])
                self.assertNotEqual(prior["project"], start["project"])
                for _ in range(400):
                    job = await call("get_project_assistant", job_id=start["job_id"])
                    if job["status"] not in ("running", "queued"):
                        break
                    await asyncio.sleep(0.2)
                self.assertEqual(job["status"], "completed", str(job)[:2000])
                self.assertEqual(job["percent"], 100)
                self.assertFalse(job["report"]["electrically_verified"])
                self.assertTrue(job["report"]["stack"]["activated_automatically"])
                self.assertEqual(job["report"]["active"]["bits"], 16)
                self.assertEqual(len(job["report"]["nets"]), 1)
                self.assertEqual(len(await call("list_layers")), 4)
                self.assertEqual(len(await call("list_analysis_jobs", kind="stitch")), 4)
                self.assertTrue(Path(job["files"]["html"]).is_file())
                saved = json.loads(Path(job["files"]["json"]).read_text(encoding="utf-8"))
                self.assertEqual(saved["status"], "completed")
            async with stdio_client(params) as streams, ClientSession(*streams) as client:
                await client.initialize()
                again = await call("get_project_assistant", include_samples=True)
                self.assertEqual(again, saved)
                duplicate = await client.call_tool("start_project_assistant", dict(name="Sample"))
                self.assertTrue(duplicate.isError)

        with tempfile.TemporaryDirectory() as root:
            asyncio.run(run(Path(root).resolve()))
