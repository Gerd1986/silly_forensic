"""Exercise the actual Python/packaged MCP net study workflow over stdio."""

import asyncio
import base64
from contextlib import closing
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import numpy as np
from PIL import Image
import tifffile


class VariantMCPTests(unittest.TestCase):
    def test_variant_workflow_and_reconnect(self):
        async def run(p):
            exe = os.environ.get("SILICONRE_TEST_MCP_EXECUTABLE")
            params = StdioServerParameters(
                command=exe or sys.executable,
                args=[]
                if exe
                else [str(Path(__file__).resolve().parents[1] / "siliconre" / "mcp_server.py")],
                env={**os.environ, "SILICONRE_PROJECT": str(p)},
            )

            async def call(tool, **kw):
                result = await client.call_tool(tool, kw)
                self.assertFalse(result.isError, str(result.content)[:500])
                v = result.structuredContent
                if v is not None:
                    return v["result"] if set(v) == {"result"} else v
                return json.loads(result.content[0].text)

            async with stdio_client(params) as streams, ClientSession(*streams) as client:
                await client.initialize()
                initial = await call("list_reconstructed_nets")
                self.assertEqual(len(initial), 2)
                self.assertEqual(initial[0]["net_id"], "net_0001")
                history = await call("get_net_history", net_id="net_0001")
                self.assertEqual(history[0]["event"], "created")
                job = await call(
                    "start_active_scan", layer="Poly", rois=[[0, 0, 180, 128]], pitch=12
                )
                key = job["job_id"]
                for _ in range(250):
                    job = await call("get_analysis_job", job_id=key)
                    if job["status"] in ("failed", "completed"):
                        break
                    await asyncio.sleep(0.1)
                self.assertEqual(job["status"], "completed", job)
                info = await call("create_net_study", name="Banks", job_id=key)
                sid = info["study_id"]
                a, b = info["variants"]
                questions = await call("get_net_study", study_id=sid, limit=1)
                self.assertEqual(questions["items"][0]["kind"], "diffusion")
                comparison = await call("compare_net_variants", study_id=sid)
                self.assertEqual(comparison["eligible"], 2)
                q = comparison["next_site"]["id"]
                self.assertEqual(comparison["variants"][1]["splits_count"], 1)
                preview = await client.call_tool("get_net_variant_preview", {"study_id": sid})
                self.assertFalse(preview.isError, str(preview.content)[:200])
                frame = next(f for f in preview.content if f.type == "image")
                with Image.open(BytesIO(base64.b64decode(frame.data))) as im:
                    self.assertEqual(im.size, (180, 128))
                new = await call(
                    "add_net_question",
                    study_id=sid,
                    expected_revision=1,
                    kind="polarity",
                    terminals=["T1.B"],
                    note="Output",
                )
                c = await call(
                    "save_net_variant",
                    study_id=sid,
                    variant_id=a["id"],
                    expected_revision=1,
                    expected_study_revision=2,
                    fork_name="C",
                    changes={new["item"]["id"]: "inverted"},
                    note="Alternate output",
                )
                self.assertEqual(c["parent"]["id"], a["id"])
                obs = await call(
                    "record_net_observation",
                    study_id=sid,
                    expected_revision=2,
                    question_id=q,
                    answer="join",
                    note="Synthetic control",
                )
                self.assertEqual(obs["revision"], 3)
                failure = await client.call_tool(
                    "record_net_observation",
                    dict(
                        study_id=sid,
                        expected_revision=2,
                        question_id=q,
                        answer="apart",
                        note="Stale",
                    ),
                )
                self.assertTrue(failure.isError)

            async with stdio_client(params) as streams, ClientSession(*streams) as client:
                await client.initialize()
                info = (await call("list_net_studies"))[0]
                self.assertEqual((info["study_id"], info["revision"]), (sid, 3))
                comparison = await call(
                    "compare_net_variants", study_id=sid, variant_ids=[a["id"], b["id"]]
                )
                self.assertEqual(comparison["eligible"], 1)
                self.assertIsNone(comparison["next_site"])
                checks = await call(
                    "get_net_variant", study_id=sid, variant_id=b["id"], section="checks"
                )
                self.assertEqual(checks["items"][0]["state"], "conflict")
                c_history = await call(
                    "get_net_variant", study_id=sid, variant_id=c["id"], section="history"
                )
                self.assertEqual(c_history["history"][0]["actor"], "MCP")
                self.assertEqual(initial, await call("list_reconstructed_nets"))

        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            raw = np.full((128, 180), 36000, np.uint16)
            raw[42:84, 24:146] += 9
            raw[12:110, 56:62] += 32
            raw[12:110, 102:108] += 32
            tifffile.imwrite(p / "poly.tif", raw, bigtiff=True)
            with closing(sqlite3.connect(p / "project.sqlite3")) as db, db:
                db.execute("CREATE TABLE layers(name TEXT PRIMARY KEY, path TEXT)")
                db.execute("INSERT INTO layers VALUES('Poly','poly.tif')")
                db.execute(
                    "CREATE TABLE trace_candidates(id INTEGER PRIMARY KEY, layer TEXT,x REAL,y REAL,width REAL,height REAL,status TEXT)"
                )
                db.executemany(
                    "INSERT INTO trace_candidates VALUES(?, 'Poly', ?,30,5,12,'accepted')",
                    [(2, 50), (5, 100)],
                )
            asyncio.run(run(p))


if __name__ == "__main__":
    unittest.main()
