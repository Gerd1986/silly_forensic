import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import tifffile
from PySide6.QtWidgets import QApplication
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"siliconre"))
from app import MainWindow
from intensity_ui import IntensityDialog


class IntensityUITests(unittest.TestCase):
    def test_dialog_and_main_tile_window(self):
        app=QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"poly.tif"
            tifffile.imwrite(path,np.tile(np.arange(32000,32064,dtype=np.uint16),(32,1)))
            main=MainWindow()
            main.viewer.show_image(str(path))
            try:
                dialog=IntensityDialog(main,path,"poly",(0,0,64,32))
                self.assertEqual(dialog.a.dtype,np.uint16)
                self.assertEqual(dialog.stats["maximum"],32063)
                self.assertFalse(dialog.preview.pixmap().isNull())
                dialog.black.setValue(32000);dialog.white.setValue(32063)
                dialog.apply_to_viewer()
                self.assertEqual(main.viewer.pix.display_settings["black"],32000)
                self.assertTrue(main.viewer.pix._tile(0,0,0).toImage().pixelColor(63,0).red()==255)
                dialog.restore_viewer()
                self.assertIsNone(main.viewer.pix.display_settings)
                dialog.close()
            finally:
                main.viewer.pix.close()
                main.close()
