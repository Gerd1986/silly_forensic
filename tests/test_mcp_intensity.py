"""Real stdio and packaged-server regression for the new native intensity tools."""
import asyncio
import base64
import hashlib
import io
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


class MCPIntensityTests(unittest.TestCase):
    def test_native_mcp_measurements_and_candidate(self):
        async def exercise(root):
            exe=os.environ.get("SILICONRE_TEST_MCP_EXECUTABLE")
            params=StdioServerParameters(command=exe or sys.executable,
                args=[] if exe else [str(Path(__file__).resolve().parents[1]/"siliconre"/"mcp_server.py")],
                env={**os.environ,"SILICONRE_PROJECT":str(root)})
            async with stdio_client(params) as streams:
                async with ClientSession(*streams) as session:
                    await session.initialize()
                    names={t.name for t in (await session.list_tools()).tools}
                    self.assertTrue({"get_image_metadata","get_pixel_values","get_histogram",
                        "get_region_statistics","get_intensity_profile","compare_regions",
                        "get_processed_image","save_intensity_candidate"}<=names)
                    async def call(tool,args):
                        result=await session.call_tool(tool,dict(layer="poly",**args))
                        self.assertFalse(result.isError,str(result.content))
                        return json.loads(result.content[0].text),result
                    before=(root/"project.sqlite3").read_bytes()
                    m,_=await call("get_image_metadata",{})
                    self.assertEqual(m["bits"],16)
                    m,_=await call("get_pixel_values",dict(x=0,y=0,width=3,height=1))
                    self.assertEqual(m["values"],[[32000,32001,32002]])
                    roi=dict(x=0,y=0,width=64,height=32)
                    m,_=await call("get_region_statistics",roi)
                    self.assertEqual(m["statistics"]["maximum"],32063)
                    m,_=await call("get_histogram",dict(**roi,bins=65536,start_bin=32000,limit=64))
                    self.assertEqual(m["counts"],[32]*64)
                    m,_=await call("get_intensity_profile",dict(x1=0,y1=0,x2=63,y2=0))
                    self.assertEqual(m["profile"]["values"],list(range(32000,32064)))
                    m,_=await call("compare_regions",dict(first=[0,0,16,5],second=[16,0,16,5]))
                    self.assertEqual(m["mean_difference"],16)
                    m,result=await call("get_processed_image",dict(**roi,black=32000,white=32063))
                    png=next(c for c in result.content if c.type=="image")
                    pixels=np.array(Image.open(io.BytesIO(base64.b64decode(png.data))))
                    self.assertEqual((pixels.min(),pixels.max()),(0,255))
                    self.assertEqual(m["display"]["source_bits"],16)
                    self.assertEqual((root/"project.sqlite3").read_bytes(),before)
                    bad=await session.call_tool("get_pixel_values",dict(layer="poly",x=0,y=0,width=5000,height=1))
                    self.assertTrue(bad.isError)
                    r,_=await call("save_intensity_candidate",dict(points=[[0,0],[2,0],[2,2]],
                                      structure="well",display_settings=m["display"]))
                    self.assertEqual(r["status"],"candidate")
                    self.assertEqual(r["provenance"]["source_bits"],16)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/"poly.tif"
            tifffile.imwrite(source,np.tile(np.arange(32000,32064,dtype=np.uint16),(32,1)))
            digest=hashlib.sha256(source.read_bytes()).digest()
            with sqlite3.connect(root/"project.sqlite3") as db:
                db.execute("CREATE TABLE layers(name TEXT PRIMARY KEY,path TEXT)")
                db.execute("INSERT INTO layers VALUES('poly','poly.tif')")
            db.close()
            asyncio.run(exercise(root))
            self.assertEqual(hashlib.sha256(source.read_bytes()).digest(),digest)
