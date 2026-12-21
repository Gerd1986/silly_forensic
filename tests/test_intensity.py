"""Regression cases for native intensity, non-destructive display and uint16 mosaics."""
import hashlib
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
import tifffile

from siliconre.intensity import metadata, read_native_roi, statistics, histogram, profile, window
from siliconre.tile_grid import stitch_tile_grid, plan_tile_grid
from siliconre.grid_registration import estimate_translation


class NativeIntensityTests(unittest.TestCase):
    def test_exact_native_values_window_and_histogram(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"poly.tif"
            data=np.tile(np.arange(32000,32064,dtype=np.uint16),(32,1))
            tifffile.imwrite(path,data)
            before=hashlib.sha256(path.read_bytes()).digest()
            a,info=read_native_roi(path,(0,0,64,32))
            self.assertEqual(info["bits"],16)
            self.assertEqual(a.dtype,np.uint16)
            np.testing.assert_array_equal(a,data)
            self.assertEqual(statistics(a)["minimum"],32000)
            self.assertEqual(statistics(a)["maximum"],32063)
            counts,step=histogram(a,65536)
            self.assertEqual(step,1)
            self.assertEqual(counts[32001],32)
            self.assertEqual(counts.sum(),a.size)
            self.assertEqual(profile(a,(0,0),(63,0))["values"],data[0].tolist())
            display,settings=window(a,32000,32063)
            self.assertEqual((display.min(),display.max()),(0,255))
            self.assertEqual(len(np.unique(display)),64)
            self.assertEqual(settings["source_bits"],16)
            self.assertEqual(window(a,auto=True,clahe_clip=2,false_color=True)[0].shape,(32,64,3))
            self.assertEqual(hashlib.sha256(path.read_bytes()).digest(),before)
            with self.assertRaises(ValueError): read_native_roi(path,(-1,0,2,2))
            with self.assertRaises(ValueError): window(a,32000,32000)
            with self.assertRaises(ValueError): histogram(a,7)

    def test_compressed_tiff_and_png_keep_depth(self):
        with tempfile.TemporaryDirectory() as folder:
            data=np.array([[0,256,32001],[32768,65534,65535]],dtype=np.uint16)
            for name in ("compressed.tif","original.png"):
                path=Path(folder)/name
                if name.endswith(".tif"):
                    tifffile.imwrite(path,data,compression="deflate")
                else:
                    Image.fromarray(data).save(path)
                self.assertEqual(metadata(path)["bits"],16)
                a,_=read_native_roi(path,(0,0,3,2))
                np.testing.assert_array_equal(a,data)

    def test_uint16_mosaic_and_mixed_depth_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            a=root/"Tile_001-001.tif";b=root/"Tile_001-002.tif"
            left=np.arange(128,dtype=np.uint16).reshape(8,16)+32000
            right=left+100
            tifffile.imwrite(a,left);tifffile.imwrite(b,right)
            originals=[a.read_bytes(),b.read_bytes()]
            target=root/"mosaic.tif"
            result=stitch_tile_grid([a,b],target,align=False)
            self.assertEqual(result["output_bits"],16)
            stitched=tifffile.imread(target)
            self.assertEqual(stitched.dtype,np.uint16)
            np.testing.assert_array_equal(stitched,np.hstack([left,right]))
            self.assertEqual([a.read_bytes(),b.read_bytes()],originals)
            tifffile.imwrite(b,right.astype(np.uint8))
            with self.assertRaisesRegex(ValueError,"mix"):
                plan_tile_grid([a,b])

    def test_registration_uses_texture_inside_one_legacy_gray_level(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            data=np.random.default_rng(42).integers(32000,32030,(128,218),dtype=np.uint16)
            a=root/"Tile_001-001.tif";b=root/"Tile_001-002.tif"
            tifffile.imwrite(a,data[:,:128]);tifffile.imwrite(b,data[:,90:])
            out=root/"mosaic.tif"
            result=stitch_tile_grid([a,b],out)
            self.assertEqual(result["size"],[218,128])
            np.testing.assert_array_equal(tifffile.imread(out),data)

    def test_fixed_window_on_bigtiff_tiles(self):
        from siliconre.bigtiff_reader import BigTiffReader
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"large.tif"
            data=np.tile(np.arange(32000,32064,dtype=np.uint16),(32,1))
            tifffile.imwrite(path,data)
            reader=BigTiffReader(path)
            try:
                first,w,h,c=reader.crop(0,0,0,32,32,dict(black=32000,white=32063))
                second,*_=reader.crop(0,32,0,32,32,dict(black=32000,white=32063))
                combined=np.hstack([np.frombuffer(raw,np.uint8).reshape(h,w,c)[:,:,0]
                                    for raw in (first,second)])
                np.testing.assert_array_equal(combined,window(data,32000,32063)[0])
            finally:
                reader.close()

    def test_native_aligned_preview_does_not_quantize(self):
        from siliconre.image_regions import render_region
        with tempfile.TemporaryDirectory() as folder:
            data=np.tile(np.arange(32000,32064,dtype=np.uint16),(32,1))
            for compression in (None,"deflate"):
                p=Path(folder)/f"{compression}.tif"
                tifffile.imwrite(p,data,compression=compression)
                raw,mask,_=render_region(p,(0,0,64,32),64,native=True)
                self.assertTrue(mask.all())
                np.testing.assert_array_equal(raw,data)
