"""SiliconRE SEM delayering desktop viewer (prototype)."""
import sys

if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--analysis-worker":
    from analysis_jobs import run_worker
    run_worker(sys.argv[2])
    sys.exit(0)

from contextlib import closing, contextmanager
import csv
import json
import sqlite3
from pathlib import Path

from PySide6.QtCore import Qt, QPointF, QEventLoop, QTimer
from PySide6.QtGui import QAction, QActionGroup, QIcon, QPainter, QPolygonF, QPixmap, QPen, QColor
from PySide6.QtWidgets import (
    QApplication, QGraphicsEllipseItem, QGraphicsPixmapItem, QGraphicsScene,
    QGraphicsView, QFileDialog, QInputDialog, QMainWindow, QMessageBox,
    QDockWidget, QListWidget, QToolBar, QSlider, QLabel, QProgressDialog,
    QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QPushButton
)

from annotations import clear_annotations, backup_annotations
from project_schema import ensure_project_schema
from layer_alignment import ensure_alignment_schema, load_alignment, save_alignment, alignment_parameters
from tiles import TiledImage
from registration import estimate_translation
from pyramid import build_pyramid
from traces import detect_traces
from candidates import CandidateRect, ensure_schema
from netgraph import add_link, list_links, connected_groups, ensure_net_schema
from vias import detect_via_candidates, ensure_via_schema, list_vias
from reconstruction import associate_via_trace, connect_vias, reconstruct, export_json, export_verilog, export_vhdl
from via_matching import suggest_via_pairs
from devices import add_device, list_devices, resolve_devices, spice_netlist
from mos_detection import detect_mos_candidates, ensure_mos_candidate_schema, list_mos_candidates
from debug_ports import analyze_debug_interfaces
from logic_analysis import KINDS, PINS, add_logic_cell, resolved_cells, analyze_sequential
from batch_import import images_in_folder
from stitching import stitch_images
from tile_grid import stitch_tile_grid, plan_tile_grid, parse_tile
from analysis_ui import AnalysisDock
from stack_ui import StackDialog
from stitch_ui import StitchDialog

def mouse_tool_icon(kind):
    """Native vector icons, independent of theme or external icon files."""
    pixmap = QPixmap(24, 24)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor("#202020"), 1.5))
    painter.setBrush(QColor("#ffffff"))
    if kind == "pointer":
        points = [(4,2),(4,21),(9,16),(13,23),(17,21),(13,14),(21,14)]
    elif kind == "overlay":
        points = [(4,12),(6,11),(9,14),(9,5),(11,4),(13,5),(13,11),
                  (13,3),(15,2),(17,3),(17,11),(18,5),(20,5),(21,7),
                  (21,16),(19,21),(11,22),(7,18)]
    else:
        painter.setBrush(QColor("#ffcc00"))
        painter.drawEllipse(8,8,8,8)
        painter.drawLine(12,2,12,8)
        painter.drawLine(12,16,12,22)
        painter.drawLine(2,12,8,12)
        painter.drawLine(16,12,22,12)
        painter.end()
        return QIcon(pixmap)
    painter.drawPolygon(QPolygonF([QPointF(x,y) for x,y in points]))
    painter.end()
    return QIcon(pixmap)


class Viewer(QGraphicsView):
    def __init__(self, window):
        super().__init__()
        self.window = window
        self.scene_ = QGraphicsScene(self)
        self.setScene(self.scene_)
        self.setRenderHints(self.renderHints())
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.pix = None
        self.overlay = None
        self.mouse_mode = "pointer"
        self._overlay_drag = None
        self._overlay_clip = None
        self._update_mouse_cursor()

    @property
    def mark_mode(self):
        return self.mouse_mode == "mark"

    @mark_mode.setter
    def mark_mode(self, enabled):
        self.set_mouse_mode("mark" if enabled else "pointer")

    def _update_mouse_cursor(self):
        cursor = (Qt.CursorShape.ClosedHandCursor if self._overlay_drag else
                  Qt.CursorShape.OpenHandCursor if self.mouse_mode == "overlay" else
                  Qt.CursorShape.CrossCursor if self.mouse_mode in ("mark", "trace") else
                  Qt.CursorShape.ArrowCursor)
        self.viewport().setCursor(cursor)

    def set_mouse_mode(self, mode):
        if mode not in ("pointer", "mark", "overlay", "trace"):
            raise ValueError("Unknown mouse mode")
        self.cancel_overlay_drag()
        if hasattr(self.window, 'research') and self.mouse_mode == 'trace' and mode != 'trace':
            self.window.research.cancel_trace()
        self.mouse_mode = mode
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag if mode == "pointer"
                         else QGraphicsView.DragMode.NoDrag)
        self._update_mouse_cursor()
        if hasattr(self.window, "mouse_actions"):
            for name, action in self.window.mouse_actions.items():
                action.setChecked(name == mode)

    def cancel_overlay_drag(self):
        if self._overlay_drag:
            item, start, _ = self._overlay_drag
            item.setPos(start)
            self._overlay_drag = None
        self._update_mouse_cursor()

    def show_image(self, path):
        self.set_mouse_mode("pointer")
        if self.pix:
            self.pix.close()
        if self.overlay:
            self.overlay.close()
        self.scene_.clear()
        self.pix = TiledImage(path)
        self.scene_.addItem(self.pix)
        self.overlay = None
        self._overlay_clip = None
        if hasattr(self.window, 'research'):
            self.window.research.active_region = None
        self.scene_.setSceneRect(self.pix.boundingRect())
        self.fitInView(self.scene_.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def show_overlay(self, path, dx=0, dy=0, opacity=0.5, rotation_deg=0, scale=1, frame=None):
        self.cancel_overlay_drag()
        if self.overlay:
            self.scene_.removeItem(self.overlay)
            self.overlay.close()
        if self._overlay_clip is not None:
            self.scene_.removeItem(self._overlay_clip)
            self._overlay_clip = None
        if frame:
            from precision_ui import PrecisionImage
            self.overlay = PrecisionImage(path, frame, self.pix.width, self.pix.height)
        else:
            self.overlay = TiledImage(path)
        self.overlay.setZValue(1)
        self.overlay.setPos(dx, dy)
        self.overlay.setRotation(rotation_deg)
        self.overlay.setScale(scale)
        self.overlay.setOpacity(opacity)
        self.scene_.addItem(self.overlay)

    def wheelEvent(self, event):
        self.cancel_overlay_drag()
        factor = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.scale(factor, factor)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            p = self.mapToScene(event.position().toPoint())
            if self.mouse_mode == "overlay":
                if self.overlay and not hasattr(self.overlay, "precision_frame") and self.overlay.boundingRect().contains(self.overlay.mapFromScene(p)):
                    self.cancel_overlay_drag()
                    self._overlay_drag = (self.overlay, QPointF(self.overlay.pos()), p)
                    self._update_mouse_cursor()
                event.accept()
                return
            if self.mark_mode:
                if self.pix and self.pix.boundingRect().contains(self.pix.mapFromScene(p)):
                    self.window.add_marker(p.x(), p.y())
                event.accept()
                return
            if self.mouse_mode == 'trace':
                if self.pix and self.pix.boundingRect().contains(p):
                    self.window.research.add_trace_point(p.x(), p.y())
                event.accept()
                return
        super().mousePressEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Return and self.mouse_mode == 'trace':
            self.window.research.run(self.window.research.finish_trace)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape:
            self.set_mouse_mode('pointer')
            event.accept()
            return
        super().keyPressEvent(event)

    def mouseMoveEvent(self, event):
        if self._overlay_drag:
            item, start, press = self._overlay_drag
            item.setPos(start + self.mapToScene(event.position().toPoint()) - press)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._overlay_drag and event.button() == Qt.MouseButton.LeftButton:
            item, start, press = self._overlay_drag
            item.setPos(start + self.mapToScene(event.position().toPoint()) - press)
            self._overlay_drag = None
            self._update_mouse_cursor()
            if item.pos() != start:
                self.window.save_overlay_drag(item, start)
            event.accept()
            return
        super().mouseReleaseEvent(event)
        self._update_mouse_cursor()

    def focusOutEvent(self, event):
        self.cancel_overlay_drag()
        super().focusOutEvent(event)

    def draw_marker(self, x, y, label):
        r = 5
        dot = self.scene_.addEllipse(x-r, y-r, 2*r, 2*r, QPen(QColor("#ffcc00"), 2))
        dot.setData(0, "marker")
        dot.setToolTip(label)

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SiliconRE 2.2.0 - SEM Delayering")
        self.resize(1300, 850)
        self.project = None
        # A desktop opened separately from the stdio client owns its own process
        # lifetime and can pick up saved work after that client has disconnected.
        from analysis_jobs import recover
        self.job_monitor = QTimer(self)
        self.job_monitor.setInterval(3000)
        self.job_monitor.timeout.connect(lambda: recover(self.project))
        self.job_monitor.timeout.connect(self.refresh_precision_overlay)
        self.assistant_project = None
        self.job_monitor.timeout.connect(self.refresh_assistant_layers)
        self.job_monitor.start()
        self.current_layer = None
        self.viewer = Viewer(self)
        self.setCentralWidget(self.viewer)
        self.layers = QListWidget()
        self.overlay_layer = None
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(50)
        self.opacity.valueChanged.connect(self.update_opacity)
        self.layers.currentTextChanged.connect(self.select_layer)
        dock = QDockWidget("Layers", self)
        dock.setWidget(self.layers)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        opacity_dock = QDockWidget("Overlay opacity", self)
        opacity_dock.setWidget(self.opacity)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, opacity_dock)
        self.research = AnalysisDock(self)
        actions = [
            ("Precision stacking...", self.open_precision),
            ("Layer stack and cell library", self.open_stack_library),
            ("Tile seams and mosaic versions", self.open_seam_review),
            ("Project assistant...", self.open_assistant),
            ("New project", self.new_project),
            ("Open project", self.open_project),
            ("Stitch selected SEM images", self.import_images),
            ("Stitch SEM image folder", self.import_folder),
            ("Pointer / neutral", self.pointer_mode),
            ("Mark point", self.toggle_mark),
            ("Move overlay", self.move_overlay_mode),
            ("Overlay layer", self.choose_overlay),
            ("Manual overlay correction...", self.align_overlay),
            ("Auto-align overlay", self.auto_align_overlay),
            ("Build TIFF pyramid", self.create_pyramid),
            ("Detect trace paths", lambda: self.research.run(self.research.extract_centerlines)),
            ("Legacy rectangle candidates", self.detect_candidates),
            ("Accept selected", lambda: self.review_selected("accepted")),
            ("Reject selected", lambda: self.review_selected("rejected")),
            ("Delete selected", self.delete_selected),
            ("Resize selected", self.resize_selected),
            ("Clear all annotations...", self.clear_all_annotations),
            ("Export candidates CSV", self.export_candidates),
            ("Connect selected", self.connect_selected),
            ("Remove selected links", self.remove_selected_links),
            ("Export manual nets JSON", self.export_nets),
            ("Detect via candidates", self.detect_vias),
            ("Review nearest via", self.review_via),
            ("Export vias JSON", self.export_vias),
            ("Associate via to trace", self.associate_via),
            ("Connect vias across layers", self.connect_layer_vias),
            ("Suggest aligned via pairs", self.suggest_aligned_vias),
            ("Export reconstructed nets", self.export_reconstruction),
            ("Add MOS transistor", self.add_mos),
            ("Delete MOS transistor", self.delete_mos),
            ("Export transistor netlist", self.export_transistors),
            ("Detect MOS candidates", self.detect_mos),
            ("Review MOS candidate", self.review_mos),
            ("Export MOS candidates JSON", self.export_mos_candidates),
            ("Analyze debug port clues", self.analyze_ports),
            ("Annotate logic cell", self.annotate_logic),
            ("Analyze sequential logic", self.analyze_logic),
            ("Research evidence", lambda: self.research.show()),
            ("Native intensity analysis...", self.open_intensity_analysis),
            ("Cell scanner and background jobs...", self.open_analysis_jobs),
            ("Active and transistor scanner...", self.open_active_scanner),
            ("Multilayer nets...", self.open_multilayer),
            ("Net variants and hypotheses...", self.open_net_variants),
            ("Schematic and simulation...", self.open_circuit),
            ("Fit", lambda: self.viewer.fitInView(self.viewer.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)),
        ]
        groups = {
            "Project": {"Project assistant...", "New project", "Open project"},
            "Layers": {"Precision stacking...", "Tile seams and mosaic versions", "Layer stack and cell library", "Stitch selected SEM images", "Stitch SEM image folder", "Overlay layer",
                       "Manual overlay correction...", "Move overlay", "Auto-align overlay", "Build TIFF pyramid"},
            "Annotations": {"Mark point", "Clear all annotations..."},
            "Traces": {"Detect trace paths", "Legacy rectangle candidates", "Accept selected", "Reject selected",
                       "Delete selected", "Resize selected", "Connect selected", "Remove selected links"},
            "Vias": {"Detect via candidates", "Review nearest via", "Associate via to trace",
                     "Connect vias across layers", "Suggest aligned via pairs"},
            "Devices": {"Add MOS transistor", "Delete MOS transistor", "Detect MOS candidates",
                        "Review MOS candidate", "Annotate logic cell"},
            "Analysis": {"Schematic and simulation...", "Multilayer nets...", "Analyze debug port clues", "Analyze sequential logic", "Research evidence", "Native intensity analysis...", "Cell scanner and background jobs...", "Active and transistor scanner...", "Net variants and hypotheses..."},
            "Export": {"Export candidates CSV", "Export manual nets JSON", "Export vias JSON",
                       "Export reconstructed nets", "Export transistor netlist", "Export MOS candidates JSON"},
            "View": {"Pointer / neutral", "Fit"},
        }
        menus = {name: self.menuBar().addMenu(name) for name in groups}
        toolbar = QToolBar("Quick access", self)
        toolbar.setObjectName("quick_access")
        self.addToolBar(toolbar)
        self.actions_by_title = {}
        self.mouse_action_group = QActionGroup(self)
        self.mouse_action_group.setExclusive(True)
        self.mouse_actions = {}
        for title, callback in actions:
            action = QAction(title, self)
            action.triggered.connect(callback)
            self.actions_by_title[title] = action
            mouse_mode = {"Pointer / neutral": "pointer", "Mark point": "mark",
                          "Move overlay": "overlay"}.get(title)
            if mouse_mode:
                action.setCheckable(True)
                action.setIcon(mouse_tool_icon(mouse_mode))
                self.mouse_action_group.addAction(action)
                self.mouse_actions[mouse_mode] = action
                if mouse_mode == "pointer":
                    action.setShortcut("Esc")
                    action.setToolTip("Pointer / neutral (Esc): leave marking or cancel an overlay drag; keep annotations")
                elif mouse_mode == "mark":
                    action.setToolTip("Mark point: click the image; click again or press Esc to leave this mode")
                else:
                    action.setToolTip("Move overlay: drag with the left mouse button; release saves; Esc cancels the drag")
            group = next(name for name, titles in groups.items() if title in titles)
            if title == "Clear all annotations...":
                menus[group].addSeparator()
            menus[group].addAction(action)
            if title in {"Project assistant...", "Open project", "Pointer / neutral", "Mark point", "Move overlay", "Overlay layer", "Fit"}:
                toolbar.addAction(action)
        self.viewer.set_mouse_mode("pointer")
        self.statusBar().showMessage("Create or open a project to begin")

    def open_assistant(self, key=""):
        from assistant_ui import AssistantDialog
        try:
            dialog = AssistantDialog(self, key if isinstance(key, str) else "")
            dialog.exec()
            dialog.deleteLater()
            self.refresh_assistant_layers()
        except (ValueError, sqlite3.Error, OSError) as exc:
            QMessageBox.warning(self, "Project assistant", str(exc))

    def show_assistant_project(self, project):
        viewer = self.viewer
        viewer.set_mouse_mode("pointer")
        for item in (viewer.pix, viewer.overlay):
            if item:
                item.close()
        viewer.scene_.clear()
        viewer.pix = viewer.overlay = viewer._overlay_clip = None
        self.research.items.clear()
        self.research.records.clear()
        self.research.active_region = self.current_layer = self.overlay_layer = None
        self.project = self.assistant_project = project
        self.refresh_layers()
        self.refresh_assistant_layers()

    def refresh_assistant_layers(self):
        if not self.project or self.project != self.assistant_project:
            return
        from analysis_jobs import recent
        try:
            with self.db() as db:
                names = [name for name, in db.execute("SELECT name FROM layers ORDER BY name")]
            known = {self.layers.item(i).text() for i in range(self.layers.count())}
            self.layers.addItems([n for n in names if n not in known])
            last = recent(self.project, 1, kind="assistant")
            if last:
                job = last[0]
                self.statusBar().showMessage(f"Project assistant · {job['status']} · {job['message']}")
            if not last or last[0]["status"] in ("completed", "cancelled"):
                self.assistant_project = None
        except (sqlite3.Error, ValueError, OSError):
            pass  # The worker may be publishing a mosaic. Try the next refresh.

    def open_circuit(self):
        if not self.project:
            QMessageBox.information(self, "Simulation", "Open a project first")
            return
        from circuit_ui import open_circuit
        try:
            open_circuit(self)
        except (ValueError, sqlite3.Error, OSError) as exc:
            QMessageBox.warning(self, "Simulation", str(exc))

    def open_multilayer(self, key=""):
        if not self.project:
            QMessageBox.information(self, "Multilayer nets", "Open a project first")
            return
        from multilayer_ui import MultilayerDialog
        try:
            dialog = MultilayerDialog(self, key if isinstance(key, str) else "")
            dialog.exec()
            dialog.deleteLater()
        except (ValueError, sqlite3.Error, OSError) as exc:
            QMessageBox.warning(self, "Multilayer nets", str(exc))

    def open_net_variants(self):
        if not self.project:
            QMessageBox.information(self, "Net variants", "Open a project first")
            return
        from net_ui import VariantDialog
        try:
            dialog = VariantDialog(self)
            dialog.exec()
            dialog.deleteLater()
        except (OSError, sqlite3.Error, ValueError) as exc:
            QMessageBox.warning(self, "Net variants", str(exc))

    def open_active_scanner(self, key=""):
        if not self.project:
            QMessageBox.information(self, "Active scanner", "Open a project first")
            return
        from active_ui import ActiveDialog
        try:
            dialog = ActiveDialog(self, key if isinstance(key, str) else "")
            dialog.exec()
            dialog.deleteLater()
        except (OSError, sqlite3.Error, ValueError) as exc:
            QMessageBox.warning(self, "Active scanner", str(exc))

    def open_analysis_jobs(self):
        if not self.project:
            QMessageBox.information(self, "Cell scanner", "Open a project first")
            return
        from analysis_job_ui import AnalysisJobsDialog
        try:
            dialog = AnalysisJobsDialog(self)
            dialog.exec()
            dialog.deleteLater()
        except (OSError, sqlite3.Error, ValueError) as exc:
            QMessageBox.warning(self, "Cell scanner", str(exc))

    def open_intensity_analysis(self):
        if not self.current_layer or self.viewer.pix is None:
            QMessageBox.information(self, "Layer required", "Select an image layer first.")
            return
        from intensity_ui import IntensityDialog
        item = self.viewer.pix
        center = self.viewer.mapToScene(self.viewer.viewport().rect().center())
        w,h=min(1024,item.width),min(1024,item.height)
        x=max(0,min(item.width-w,round(center.x()-w/2)))
        y=max(0,min(item.height-h,round(center.y()-h/2)))
        try:
            IntensityDialog(self,item.filename,self.current_layer,(x,y,w,h)).exec()
        except (ValueError,OSError) as exc:
            QMessageBox.warning(self,"Native intensity analysis",str(exc))

    def open_precision(self, key=""):
        if not self.project:
            QMessageBox.information(self, "Precision stacking", "Open a project first")
            return
        from precision_ui import PrecisionDialog
        try:
            dialog = PrecisionDialog(self, key if isinstance(key, str) else "")
            dialog.exec()
            dialog.deleteLater()
        except (ValueError, sqlite3.Error, OSError) as exc:
            QMessageBox.warning(self, "Precision stacking", str(exc))

    def open_stack_library(self):
        if not self.project or not self.current_layer:
            QMessageBox.information(self, "Layer stack", "Open a project and select an image layer first")
            return
        dialog = StackDialog(self)
        dialog.exec()
        dialog.deleteLater()

    def open_seam_review(self):
        if not self.project or not self.current_layer:
            QMessageBox.information(self, "Tile seams", "Open a project and select a mosaic layer first")
            return
        dialog = StitchDialog(self)
        dialog.exec()
        dialog.deleteLater()

    @contextmanager
    def db(self):
        with closing(sqlite3.connect(str(self.project / "project.sqlite3"))) as db:
            with db:
                yield db

    def clear_all_annotations(self):
        if not self.project:
            QMessageBox.information(self, "Project required", "Create or open a project first")
            return
        answer = QMessageBox.warning(
            self, "Clear all annotations",
            "Delete ALL annotations on ALL layers?\n\n"
            "This removes markers, trace/via/MOS candidates (including accepted and rejected), "
            "manual links, transistor annotations, logic cells, cell templates, searches, matches, net histories, variant studies and research evidence.\n"
            "Images, layers, global/regional alignments and frozen simulation snapshots are kept.\n"
            "A database backup is created first; restore clear-all from that backup.\n"
            "Research undo/redo history is disabled across clear-all.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel)
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            with self.db() as db:
                backup = backup_annotations(db, self.project)
                deleted = clear_annotations(db)
        except (OSError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Clear failed", str(exc))
            return
        for item in list(self.viewer.scene_.items()):
            if isinstance(item, CandidateRect) or item.data(0) in {
                    "marker", "manual_link", "via_candidate", "mos_candidate", "cell_overlay"}:
                self.viewer.scene_.removeItem(item)
        self.viewer.mark_mode = False
        self.research.refresh()
        self.statusBar().showMessage(
            f"Cleared {sum(deleted.values())} annotation records across all layers; backup: {backup}")

    def new_project(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose project directory")
        if not folder:
            return
        self.viewer.set_mouse_mode("pointer")
        self.project = Path(folder)
        with self.db() as db:
            ensure_project_schema(db)
        self.refresh_layers()

    def open_project(self):
        folder = QFileDialog.getExistingDirectory(self, "Open project directory")
        if not folder:
            return
        self.viewer.set_mouse_mode("pointer")
        self.project = Path(folder)
        if not (self.project / "project.sqlite3").exists():
            QMessageBox.warning(self, "Invalid project", "No project.sqlite3 found")
            self.project = None
            return
        with self.db() as db:
            ensure_alignment_schema(db)
            ensure_schema(db)
            reconstruct(db)
        self.refresh_layers()

    def refresh_layers(self):
        self.layers.clear()
        with self.db() as db:
            for (name,) in db.execute("SELECT name FROM layers ORDER BY name"):
                self.layers.addItem(name)

    def _import_many(self, paths):
        if not self.project:
            QMessageBox.information(self,"Project required","Create or open a project first")
            return
        sources=[str(Path(p).resolve()) for p in paths]
        if len(sources)<2:
            QMessageBox.warning(self,"Stitch images","Select at least two overlapping images")
            return
        detected=all(parse_tile(path) is not None for path in sources)
        methods=["Tile grid (automatic overlap alignment)",
                 "Tile grid (edge-to-edge, no overlap)", "Automatic image matching",
                 "Tile grid (known acquisition overlap)"]
        method,ok=QInputDialog.getItem(self,"Stitching mode","Assembly method:",
                                      methods,0 if detected else 2,False)
        if not ok:
            return
        grid_mode=method in (methods[0],methods[1],methods[3])
        align_grid=method in (methods[0],methods[3])
        known_overlap=None
        if method==methods[3]:
            horizontal,ok=QInputDialog.getDouble(self,"Acquisition overlap",
                "Known horizontal overlap from scan setup (%):",10.,.1,95.,3)
            if not ok:
                return
            vertical,ok=QInputDialog.getDouble(self,"Acquisition overlap",
                "Known vertical overlap from scan setup (%):",horizontal,.1,95.,3)
            if not ok:
                return
            known_overlap=(horizontal,vertical)
        if grid_mode:
            try:
                preview=plan_tile_grid(sources)
            except (ValueError,OSError) as exc:
                QMessageBox.warning(self,"Tile grid",str(exc))
                return
            gaps=len(preview["missing"])
            if gaps and QMessageBox.question(self,"Missing tiles",
                    f"Grid has {gaps} missing positions. Fill them with gray placeholders?")!=QMessageBox.StandardButton.Yes:
                return
        name,ok=QInputDialog.getText(self,"Stitch images","New layer name (e.g. M1):")
        if not ok or not name.strip():
            return
        name=name.strip()
        with self.db() as db:
            if db.execute("SELECT 1 FROM layers WHERE name=? COLLATE NOCASE",(name,)).fetchone():
                QMessageBox.warning(self,"Stitch images","Layer name already exists")
                return
        output_dir=self.project/"stitched_layers"
        output_dir.mkdir(parents=True,exist_ok=True)
        import re
        safe=re.sub(r"[^A-Za-z0-9_-]+","_",name).strip("_") or "layer"
        output=output_dir/(safe+".tif")
        if output.exists():
            QMessageBox.warning(self,"Stitch images","Output filename already exists")
            return
        if QMessageBox.question(self,"Stitch images",
            f"Automatically align and stitch {len(sources)} overlapping images into one layer '{name}'?\n"
            "This may take time. If alignment fails, no layer will be created.")!=QMessageBox.StandardButton.Yes:
            return
        dialog=QProgressDialog("Preparing SEM tiles...","Cancel",0,1000,self)
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.show()
        def report(done,total,message):
            dialog.setLabelText(message)
            dialog.setValue(int(1000*done/max(total,1)))
            QApplication.processEvents()
            if dialog.wasCanceled():
                raise InterruptedError("Stitching cancelled")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            result=(stitch_tile_grid(sources,output,align=align_grid,overlap=known_overlap,progress=report) if grid_mode
                    else stitch_images(sources,output))
            with self.db() as db:
                db.execute("INSERT INTO layers(name,path) VALUES (?,?)",(name,str(output)))
        except InterruptedError:
            self.statusBar().showMessage("Stitching cancelled")
            return
        except Exception as exc:
            QMessageBox.warning(self,"Stitch images",str(exc))
            return
        finally:
            dialog.close()
            QApplication.restoreOverrideCursor()
        self.refresh_layers()
        matches=self.layers.findItems(name,Qt.MatchFlag.MatchExactly)
        if matches:
            self.layers.setCurrentItem(matches[0])
        self.statusBar().showMessage(
            f"Stitched {len(sources)} images into {name}: {result['size'][0]} x {result['size'][1]}"
            f"; {result.get('review_required_edges',0)} neighbor connections marked for review")

    def import_images(self):
        if not self.project:
            QMessageBox.information(self,"Project required","Create or open a project first")
            return
        paths,_=QFileDialog.getOpenFileNames(self,"Select overlapping SEM images","",
                            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)")
        if paths:
            self._import_many(paths)

    def import_folder(self):
        if not self.project:
            QMessageBox.information(self,"Project required","Create or open a project first")
            return
        folder=QFileDialog.getExistingDirectory(self,"Select SEM image folder")
        if not folder:
            return
        recursive=QMessageBox.question(self,"Folder stitching",
            "Include images in subfolders too?",
            QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)==QMessageBox.StandardButton.Yes
        try:
            self._import_many(images_in_folder(folder,recursive))
        except (ValueError,OSError) as exc:
            QMessageBox.warning(self,"Folder stitching",str(exc))

    def select_layer(self, name):
        if not name or not self.project:
            return
        with self.db() as db:
            row = db.execute("SELECT path FROM layers WHERE name=?", (name,)).fetchone()
            markers = db.execute("SELECT x,y,label FROM markers WHERE layer=?", (name,)).fetchall()
            ensure_schema(db)
            candidates = db.execute("SELECT id,layer,x,y,width,height,status FROM trace_candidates WHERE layer=?", (name,)).fetchall()
        if not row:
            return
        try:
            self.viewer.show_image(self.project / row[0])
            self.current_layer = name
            self.overlay_layer = None
            for x,y,label in markers:
                self.viewer.draw_marker(x,y,label)
            for candidate in candidates:
                self.show_candidate(candidate)
            self.refresh_link_lines()
            self.show_vias()
            self.show_mos_candidates()
            self.statusBar().showMessage(name + " - " + row[0])
            self.research.refresh()
        except Exception as exc:
            QMessageBox.warning(self, "Image error", str(exc))

    def choose_overlay(self):
        if not self.current_layer:
            return
        with self.db() as db:
            options = [row[0] for row in db.execute("SELECT name FROM layers WHERE name != ? ORDER BY name", (self.current_layer,))]
        if not options:
            return
        name, ok = QInputDialog.getItem(self, "Overlay layer", "Layer:", options, 0, False)
        if not ok:
            return
        try:
            self.display_pair(name)
        except (ValueError, OSError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Overlay layer", str(exc))

    def display_pair(self, name):
        from precision_geometry import pair
        from image_regions import layer_path
        with self.db() as db:
            path = layer_path(db, self.project, name)
            frame = pair(db, self.project, self.current_layer, name)
            parameters = (0, 0, 0, 1)
            if frame is None:
                try:
                    parameters = alignment_parameters(load_alignment(db, self.current_layer, name))
                except ValueError as exc:
                    if "No saved alignment" not in str(exc):
                        raise
        self.pointer_mode()
        dx, dy, angle, scale = parameters
        self.viewer.show_overlay(path, dx, dy, self.opacity.value()/100, angle, scale, frame=frame)
        self.overlay_layer = name
        self.research.active_region = None
        self.statusBar().showMessage(name + ("  ·  Precision stack " + frame["precision"]["job_id"][:8]
                                             if frame else "  ·  Manual stack"))

    def refresh_precision_overlay(self):
        if (not self.project or not self.overlay_layer or not self.viewer.overlay or
                self.research.active_region or self.viewer._overlay_drag or QApplication.activeModalWidget()):
            return
        from precision_geometry import pair
        try:
            with self.db() as db:
                frame = pair(db, self.project, self.current_layer, self.overlay_layer)
            previous = getattr(self.viewer.overlay, "precision_frame", None)
            old_id = previous["precision"]["job_id"] if previous else None
            new_id = frame["precision"]["job_id"] if frame else None
            if old_id != new_id:
                self.display_pair(self.overlay_layer)
            elif previous:
                self.viewer.overlay.setVisible(True)
        except (ValueError, OSError, sqlite3.Error) as exc:
            if hasattr(self.viewer.overlay, "precision_frame"):
                self.viewer.overlay.setVisible(False)
            self.statusBar().showMessage(str(exc))

    def precision_locked(self):
        if not hasattr(self.viewer.overlay, "precision_frame"):
            return False
        QMessageBox.information(self, "Precision stack active",
                                "Open Layers → Precision stacking to refine or return to the manual stack.")
        return True

    def align_overlay(self):
        if self.precision_locked():
            return
        if self.research.active_region:
            QMessageBox.information(self, "Regional overlay active", "Use Edit / review in Research evidence, or switch to Global overlay first")
            return
        if not self.overlay_layer or not self.viewer.overlay:
            QMessageBox.information(self, "Select overlay", "Select an overlay layer first")
            return
        overlay = self.viewer.overlay
        original = (overlay.pos().x(), overlay.pos().y(), overlay.rotation(), overlay.scale())
        dialog = QDialog(self)
        dialog.setWindowTitle("Manual overlay correction")
        form = QFormLayout(dialog)
        note = QLabel("Live preview; Save stores this layer pair for GUI and MCP.\n"
                      "Rotation is clockwise around the overlay's top-left (0,0);\n"
                      "scaling and rotation precede the X/Y offsets.", dialog)
        form.addRow(note)
        boxes = []
        specs = [("X offset (base pixels)", original[0], -1000000, 1000000, 2, 1),
                 ("Y offset (base pixels)", original[1], -1000000, 1000000, 2, 1),
                 ("Clockwise rotation (degrees)", original[2], -360, 360, 4, .01),
                 ("Uniform scale (%)", original[3]*100, 1, 10000, 4, .01)]
        for label, value, low, high, decimals, step in specs:
            box = QDoubleSpinBox(dialog)
            box.setRange(low, high)
            box.setDecimals(decimals)
            box.setSingleStep(step)
            box.setValue(value)
            form.addRow(label, box)
            boxes.append(box)
        def preview():
            overlay.setPos(boxes[0].value(), boxes[1].value())
            overlay.setRotation(boxes[2].value())
            overlay.setScale(boxes[3].value()/100)
        for box in boxes:
            box.valueChanged.connect(preview)
        reset = QPushButton("Reset to original image coordinates", dialog)
        def reset_values():
            for box, value in zip(boxes, (0, 0, 0, 100)):
                box.setValue(value)
        reset.clicked.connect(reset_values)
        form.addRow(reset)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save |
                                  QDialogButtonBox.StandardButton.Cancel, parent=dialog)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        saved = False
        try:
            if dialog.exec() == QDialog.DialogCode.Accepted:
                with self.db() as db:
                    save_alignment(db, self.current_layer, self.overlay_layer,
                                   boxes[0].value(), boxes[1].value(),
                                   boxes[2].value(), boxes[3].value()/100)
                saved = True
                self.statusBar().showMessage(
                    f"Saved manual correction: dx={boxes[0].value():.2f}, dy={boxes[1].value():.2f}, "
                    f"rotation={boxes[2].value():.4f} deg, scale={boxes[3].value():.4f}%")
        except (sqlite3.Error, ValueError) as exc:
            QMessageBox.warning(self, "Alignment not saved", str(exc))
        finally:
            if not saved:
                overlay.setPos(original[0], original[1])
                overlay.setRotation(original[2])
                overlay.setScale(original[3])

    def auto_align_overlay(self):
        if self.precision_locked():
            return
        if self.research.active_region:
            QMessageBox.information(self, "Regional overlay active", "Switch to Global overlay before automatic alignment")
            return
        if not self.current_layer or not self.overlay_layer:
            QMessageBox.information(self, "Select overlay", "Select an overlay layer first")
            return
        if self.viewer.overlay and (abs(self.viewer.overlay.rotation()) > 1e-9 or
                                    abs(self.viewer.overlay.scale()-1) > 1e-9):
            QMessageBox.information(self, "Manual correction active",
                "Automatic alignment currently estimates translation only.\n"
                "Keep your manual rotation/scale, or reset them in Manual overlay correction first.")
            return
        with self.db() as db:
            base = db.execute("SELECT path FROM layers WHERE name=?", (self.current_layer,)).fetchone()[0]
            overlay = db.execute("SELECT path FROM layers WHERE name=?", (self.overlay_layer,)).fetchone()[0]
        self.statusBar().showMessage("Preparing bounded previews for automatic translation...")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        try:
            dx, dy, confidence = estimate_translation(base, overlay)
            if confidence < 0.1:
                QMessageBox.warning(self, "Weak registration",
                    f"No reliable translation found (response {confidence:.3f}). No change applied.\n"
                    "Different layer structures, rotation or scale changes can prevent translation-only alignment.")
                return
            self.viewer.overlay.setPos(dx, dy)
            with self.db() as db:
                save_alignment(db, self.current_layer, self.overlay_layer, dx, dy)
            self.statusBar().showMessage(f"Auto alignment: dx={dx:.1f}, dy={dy:.1f}, response={confidence:.3f}")
        except Exception as exc:
            QMessageBox.warning(self, "Registration failed", str(exc))
        finally:
            QApplication.restoreOverrideCursor()

    def create_pyramid(self):
        if not self.current_layer:
            return
        with self.db() as db:
            source = db.execute("SELECT path FROM layers WHERE name=?", (self.current_layer,)).fetchone()[0]
        destination, _ = QFileDialog.getSaveFileName(self, "Save tiled pyramid", str(self.project / (self.current_layer + "_pyramid.tif")), "TIFF (*.tif)")
        if not destination:
            return
        try:
            build_pyramid(source, destination)
            self.statusBar().showMessage("Pyramid saved: " + destination)
        except Exception as exc:
            QMessageBox.warning(self, "Pyramid failed", str(exc))

    def detect_candidates(self):
        if not self.current_layer:
            return
        with self.db() as db:
            image_path = db.execute("SELECT path FROM layers WHERE name=?", (self.current_layer,)).fetchone()[0]
        view_rect = self.viewer.mapToScene(self.viewer.viewport().rect()).boundingRect()
        image_rect = self.viewer.pix.boundingRect()
        roi = view_rect.intersected(image_rect)
        x, y = max(0, int(roi.left())), max(0, int(roi.top()))
        width, height = int(roi.width()), int(roi.height())
        if width < 1 or height < 1:
            return
        if width * height > 12000000:
            QMessageBox.warning(self, "ROI too large", "Zoom in to a region smaller than 12 megapixels")
            return
        from intensity import metadata
        try:
            bits = metadata(image_path)["bits"]
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Trace candidates", str(exc))
            return
        threshold, ok = QInputDialog.getInt(self, "Trace candidates",
            f"Native {bits}-bit threshold (0 = Otsu):", 0, 0, (1 << bits) - 1)
        if not ok:
            return
        try:
            regions = detect_traces(image_path, (x, y, width, height), threshold)
            with self.db() as db:
                ensure_schema(db)
                for region in regions:
                    cursor = db.execute(
                        "INSERT INTO trace_candidates(layer,x,y,width,height,status) VALUES (?,?,?,?,?,?)",
                        (self.current_layer, region["x"], region["y"], region["width"], region["height"], "candidate"))
                    self.show_candidate((cursor.lastrowid, self.current_layer, region["x"], region["y"],
                                         region["width"], region["height"], "candidate"))
            self.statusBar().showMessage(f"{len(regions)} unverified trace candidates in visible region")
        except Exception as exc:
            QMessageBox.warning(self, "Trace detection failed", str(exc))

    def show_candidate(self, row):
        item = CandidateRect(*row, self.save_candidate)
        self.viewer.scene_.addItem(item)

    def save_candidate(self, item):
        with self.db() as db:
            db.execute("UPDATE trace_candidates SET x=?,y=?,width=?,height=?,status=? WHERE id=? AND layer=?",
                       (item.pos().x(), item.pos().y(), item.rect().width(), item.rect().height(),
                        item.status, item.row_id, item.layer))
            reconstruct(db)
        self.refresh_link_lines()

    def review_selected(self, status):
        for item in self.viewer.scene_.selectedItems():
            if isinstance(item, CandidateRect):
                item.set_status(status)

    def delete_selected(self):
        items = [item for item in self.viewer.scene_.selectedItems() if isinstance(item, CandidateRect)]
        with self.db() as db:
            for item in items:
                ensure_net_schema(db)
                db.execute("DELETE FROM candidate_links WHERE layer=? AND (source_id=? OR target_id=?)", (item.layer, item.row_id, item.row_id))
                db.execute("DELETE FROM trace_candidates WHERE id=? AND layer=?", (item.row_id, item.layer))
                self.viewer.scene_.removeItem(item)
            reconstruct(db)
        self.refresh_link_lines()

    def resize_selected(self):
        items = [item for item in self.viewer.scene_.selectedItems() if isinstance(item, CandidateRect)]
        if len(items) != 1:
            QMessageBox.information(self, "Resize", "Select exactly one candidate rectangle")
            return
        item = items[0]
        width, ok = QInputDialog.getDouble(self, "Resize candidate", "Width (pixels):", item.rect().width(), 1, 1000000, 1)
        if not ok:
            return
        height, ok = QInputDialog.getDouble(self, "Resize candidate", "Height (pixels):", item.rect().height(), 1, 1000000, 1)
        if not ok:
            return
        item.setRect(0, 0, width, height)
        self.save_candidate(item)
        self.refresh_link_lines()

    def export_candidates(self):
        if not self.current_layer:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export candidates CSV",
                                              str(self.project / (self.current_layer + "_candidates.csv")),
                                              "CSV (*.csv)")
        if not path:
            return
        with self.db() as db:
            ensure_schema(db)
            rows = db.execute("SELECT id,layer,x,y,width,height,status FROM trace_candidates WHERE layer=? ORDER BY id",
                              (self.current_layer,)).fetchall()
        with open(path, "w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(("id", "layer", "x", "y", "width", "height", "status"))
            writer.writerows(rows)
        self.statusBar().showMessage(f"Exported {len(rows)} candidates to {path}")

    def refresh_link_lines(self):
        if not self.current_layer:
            return
        for item in list(self.viewer.scene_.items()):
            if item.data(0) == "manual_link":
                self.viewer.scene_.removeItem(item)
        candidates = {item.row_id: item for item in self.viewer.scene_.items()
                      if isinstance(item, CandidateRect)}
        with self.db() as db:
            links = list_links(db, self.current_layer)
        for edge in links:
            a = candidates.get(edge["source_id"])
            b = candidates.get(edge["target_id"])
            if a is None or b is None:
                continue
            pa = a.mapToScene(a.rect().center())
            pb = b.mapToScene(b.rect().center())
            line = self.viewer.scene_.addLine(pa.x(), pa.y(), pb.x(), pb.y(), QPen(QColor("#ff66ff"), 2))
            line.setZValue(4)
            line.setData(0, "manual_link")
            line.setToolTip("Manual visual connection; electrical continuity unverified")

    def connect_selected(self):
        items = [item for item in self.viewer.scene_.selectedItems() if isinstance(item, CandidateRect)]
        if len(items) != 2:
            QMessageBox.information(self, "Connect", "Select exactly two accepted candidates (Ctrl+click)")
            return
        try:
            with self.db() as db:
                add_link(db, self.current_layer, items[0].row_id, items[1].row_id)
                reconstruct(db)
            self.refresh_link_lines()
            self.statusBar().showMessage("Manual connection saved (not electrically verified)")
        except ValueError as exc:
            QMessageBox.warning(self, "Connect", str(exc))

    def remove_selected_links(self):
        items = [item for item in self.viewer.scene_.selectedItems() if isinstance(item, CandidateRect)]
        if len(items) != 2:
            QMessageBox.information(self, "Remove connection", "Select exactly two connected candidates")
            return
        a, b = sorted((items[0].row_id, items[1].row_id))
        with self.db() as db:
            ensure_net_schema(db)
            db.execute("DELETE FROM candidate_links WHERE layer=? AND source_id=? AND target_id=?",
                       (self.current_layer, a, b))
            reconstruct(db)
        self.refresh_link_lines()
        self.statusBar().showMessage("Manual connection removed")

    def export_nets(self):
        if not self.current_layer:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export manual nets",
                                              str(self.project / (self.current_layer + "_manual_nets.json")),
                                              "JSON (*.json)")
        if not path:
            return
        with self.db() as db:
            payload = {"layer": self.current_layer, "verified": False,
                       "note": "Manual visual links only; electrical continuity unverified",
                       "links": list_links(db, self.current_layer),
                       "groups": connected_groups(db, self.current_layer)}
        with open(path, "w", encoding="utf-8") as out:
            json.dump(payload, out, indent=2)
        self.statusBar().showMessage("Manual connectivity exported")

    def show_vias(self):
        if not self.current_layer:
            return
        for item in list(self.viewer.scene_.items()):
            if item.data(0) == "via_candidate":
                self.viewer.scene_.removeItem(item)
        with self.db() as db:
            vias = list_vias(db, self.current_layer)
        for via in vias:
            x, y, r = via["x"], via["y"], via["radius"]
            color = {"candidate":"#ffff00","accepted":"#00ff66","rejected":"#ff5555"}[via["status"]]
            circle = self.viewer.scene_.addEllipse(x-r,y-r,2*r,2*r,QPen(QColor(color),2))
            circle.setZValue(7)
            circle.setData(0, "via_candidate")
            circle.setToolTip(f"Via-like candidate #{via['id']} ({via['status']}); unverified")

    def detect_vias(self):
        if not self.current_layer or not self.viewer.pix:
            return
        with self.db() as db:
            image_path = db.execute("SELECT path FROM layers WHERE name=?", (self.current_layer,)).fetchone()[0]
        roi = self.viewer.mapToScene(self.viewer.viewport().rect()).boundingRect().intersected(
            self.viewer.pix.sceneBoundingRect())
        x, y = max(0, int(roi.left())), max(0, int(roi.top()))
        w, h = int(roi.right())-x, int(roi.bottom())-y
        if w < 1 or h < 1 or w*h > 12_000_000:
            QMessageBox.warning(self, "Via detection", "Zoom into an image region smaller than 12 MP")
            return
        radius, ok = QInputDialog.getInt(self, "Via-like features", "Maximum radius (pixels):", 30, 3, 500)
        if not ok:
            return
        try:
            proposals = detect_via_candidates(image_path, (x,y,w,h), max_radius=radius)
            with self.db() as db:
                ensure_via_schema(db)
                db.executemany("INSERT INTO via_candidates(layer,x,y,radius) VALUES (?,?,?,?)",
                               [(self.current_layer, v["x"], v["y"], v["radius"]) for v in proposals])
            self.show_vias()
            self.statusBar().showMessage(f"{len(proposals)} unverified via-like circular features")
        except Exception as exc:
            QMessageBox.warning(self, "Via detection", str(exc))

    def review_via(self):
        if not self.current_layer:
            return
        with self.db() as db:
            vias = list_vias(db, self.current_layer)
        if not vias:
            return
        labels = [f"#{v['id']} ({v['x']:.0f},{v['y']:.0f}) {v['status']}" for v in vias]
        choice, ok = QInputDialog.getItem(self, "Review via", "Candidate:", labels, 0, False)
        if not ok:
            return
        status, ok = QInputDialog.getItem(self, "Review via", "Status:", ["candidate","accepted","rejected"], 0, False)
        if not ok:
            return
        selected = vias[labels.index(choice)]
        with self.db() as db:
            db.execute("UPDATE via_candidates SET status=? WHERE id=? AND layer=?",
                       (status, selected["id"], self.current_layer))
            reconstruct(db)
        self.show_vias()

    def export_vias(self):
        if not self.current_layer:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export via candidates",
                                              str(self.project / (self.current_layer + "_vias.json")), "JSON (*.json)")
        if not path:
            return
        with self.db() as db:
            data = list_vias(db, self.current_layer)
        with open(path, "w", encoding="utf-8") as out:
            json.dump({"layer": self.current_layer, "electrically_verified": False,
                       "via_like_candidates": data}, out, indent=2)
        self.statusBar().showMessage(f"Exported {len(data)} via-like candidates")

    def associate_via(self):
        if not self.current_layer:
            return
        with self.db() as db:
            vias = [v for v in list_vias(db,self.current_layer,"accepted")]
            traces = db.execute("SELECT id FROM trace_candidates WHERE layer=? AND status='accepted' ORDER BY id",
                                (self.current_layer,)).fetchall()
        if not vias or not traces:
            QMessageBox.information(self,"Association","Accept a via and a trace in this layer first")
            return
        via, ok = QInputDialog.getItem(self,"Associate via","Via ID:",[str(v["id"]) for v in vias],0,False)
        if not ok:
            return
        trace, ok = QInputDialog.getItem(self,"Associate via","Trace ID:",[str(t[0]) for t in traces],0,False)
        if not ok:
            return
        try:
            with self.db() as db:
                associate_via_trace(db,int(via),int(trace))
                reconstruct(db)
            self.statusBar().showMessage("Manual via-to-trace association saved")
        except ValueError as exc:
            QMessageBox.warning(self,"Association",str(exc))

    def connect_layer_vias(self):
        if not self.current_layer:
            return
        with self.db() as db:
            ensure_via_schema(db)
            rows = db.execute("SELECT id,layer FROM via_candidates WHERE status='accepted' ORDER BY layer,id").fetchall()
        if len(set(layer for _,layer in rows)) < 2:
            QMessageBox.information(self,"Cross-layer via","Accept vias on at least two different layers")
            return
        options = [f"{layer}: #{ident}" for ident,layer in rows]
        first, ok = QInputDialog.getItem(self,"Cross-layer via","First via:",options,0,False)
        if not ok:
            return
        second, ok = QInputDialog.getItem(self,"Cross-layer via","Second via:",options,0,False)
        if not ok:
            return
        a=rows[options.index(first)][0]
        b=rows[options.index(second)][0]
        try:
            with self.db() as db:
                connect_vias(db,a,b)
                reconstruct(db)
            self.statusBar().showMessage("Manual cross-layer via link saved; electrical continuity unverified")
        except ValueError as exc:
            QMessageBox.warning(self,"Cross-layer via",str(exc))

    def suggest_aligned_vias(self):
        if not self.current_layer:
            return
        with self.db() as db:
            options=[row[0] for row in db.execute(
                "SELECT name FROM layers WHERE name != ? ORDER BY name",(self.current_layer,))]
        if not options:
            return
        overlay,ok=QInputDialog.getItem(self,"Via pairing","Compare with layer:",options,0,False)
        if not ok:
            return
        tolerance,ok=QInputDialog.getDouble(self,"Via pairing","Maximum center distance (pixels):",10,0.1,10000,1)
        if not ok:
            return
        try:
            with self.db() as db:
                proposals=suggest_via_pairs(db,self.current_layer,overlay,tolerance,self.project)
            if not proposals:
                QMessageBox.information(self,"Via pairing","No matching accepted via candidates")
                return
            choices=[f"Via #{p['via_a']}  #{p['via_b']} ({p['distance_px']:.2f} px)" for p in proposals]
            choice,ok=QInputDialog.getItem(self,"Review suggested pair",
                                            "Select one proposed pair to connect:",choices,0,False)
            if not ok:
                return
            selected=proposals[choices.index(choice)]
            answer=QMessageBox.question(self,"Confirm manual link",
                "Save this visually suggested cross-layer connection? Electrical continuity is NOT verified.")
            if answer != QMessageBox.StandardButton.Yes:
                return
            with self.db() as db:
                connect_vias(db,selected["via_a"],selected["via_b"])
            self.statusBar().showMessage("Reviewed cross-layer via link saved")
        except ValueError as exc:
            QMessageBox.warning(self,"Via pairing",str(exc))

    def export_reconstruction(self):
        if not self.project:
            return
        path, chosen = QFileDialog.getSaveFileName(
            self,"Export reconstructed nets",str(self.project / "siliconre_nets.json"),
            "JSON (*.json);;Verilog (*.v);;VHDL (*.vhd)")
        if not path:
            return
        ext=Path(path).suffix.lower()
        if ext not in (".json",".v",".vhd",".vhdl"):
            ext={"JSON (*.json)":".json","Verilog (*.v)":".v","VHDL (*.vhd)":".vhd"}.get(chosen,".json")
            path += ext
        with self.db() as db:
            result = export_verilog(db) if ext==".v" else export_vhdl(db) if ext in (".vhd",".vhdl") else export_json(db)
        with open(path,"w",encoding="utf-8") as stream:
            stream.write(result)
        self.statusBar().showMessage(f"Exported structural connectivity: {path}")

    def add_mos(self):
        if not self.current_layer or not self.project:
            return
        with self.db() as db:
            rows=db.execute("SELECT id FROM trace_candidates WHERE status='accepted' ORDER BY id").fetchall()
        if len(rows)<3:
            QMessageBox.information(self,"MOS","Accept at least three trace candidates before mapping G/D/S")
            return
        name,ok=QInputDialog.getText(self,"MOS annotation","Unique device name (letters, digits, underscore):")
        if not ok:
            return
        kind,ok=QInputDialog.getItem(self,"MOS annotation","Type:",["nmos","pmos"],0,False)
        if not ok:
            return
        choices=[str(row[0]) for row in rows]
        pins=[]
        for terminal in ("Gate","Drain","Source"):
            value,ok=QInputDialog.getItem(self,"MOS terminal",f"{terminal} accepted trace ID:",choices,0,False)
            if not ok:
                return
            pins.append(int(value))
        bulk_choices=["(unmapped)"]+choices
        bulk,ok=QInputDialog.getItem(self,"MOS terminal","Bulk accepted trace ID (optional):",bulk_choices,0,False)
        if not ok:
            return
        rect=self.viewer.mapToScene(self.viewer.viewport().rect()).boundingRect()
        center=rect.center()
        try:
            with self.db() as db:
                add_device(db,name,kind,self.current_layer,center.x(),center.y(),
                           *pins,None if bulk=="(unmapped)" else int(bulk))
            self.statusBar().showMessage(f"Annotated {kind} {name} with manually selected terminals")
        except (ValueError,sqlite3.IntegrityError) as exc:
            QMessageBox.warning(self,"MOS annotation",str(exc))

    def delete_mos(self):
        if not self.project:
            return
        with self.db() as db:
            devices=list_devices(db)
        if not devices:
            return
        names=[d["name"] for d in devices]
        choice,ok=QInputDialog.getItem(self,"Delete MOS transistor","Device:",names,0,False)
        if not ok:
            return
        if QMessageBox.question(self,"Confirm deletion",f"Delete annotated device {choice}?") != QMessageBox.StandardButton.Yes:
            return
        with self.db() as db:
            db.execute("DELETE FROM mos_devices WHERE name=?",(choice,))
        self.statusBar().showMessage(f"Deleted annotated MOS device {choice}")

    def export_transistors(self):
        if not self.project:
            return
        path,_=QFileDialog.getSaveFileName(self,"Export MOS SPICE netlist",
                                            str(self.project/"siliconre_mos.cir"),"SPICE (*.cir)")
        if not path:
            return
        with self.db() as db:
            output=spice_netlist(db)
        with open(path,"w",encoding="utf-8") as stream:
            stream.write(output)
        self.statusBar().showMessage(f"Exported annotated MOS devices: {path}")

    def show_mos_candidates(self):
        if not self.current_layer:
            return
        for item in list(self.viewer.scene_.items()):
            if item.data(0)=="mos_candidate":
                self.viewer.scene_.removeItem(item)
        with self.db() as db:
            rows=list_mos_candidates(db,self.current_layer)
        for c in rows:
            color={"candidate":"#ffa500","accepted":"#00ff66","rejected":"#ff5555"}[c["status"]]
            rect=self.viewer.scene_.addRect(c["x"],c["y"],c["width"],c["height"],QPen(QColor(color),2))
            rect.setZValue(8)
            rect.setData(0,"mos_candidate")
            rect.setToolTip(f"MOS crossing candidate #{c['id']} ({c['status']}); not a verified transistor")

    def detect_mos(self):
        if not self.current_layer or not self.viewer.pix:
            return
        with self.db() as db:
            layers=dict(db.execute("SELECT name,path FROM layers"))
        options=[name for name in layers if name!=self.current_layer]
        if not options:
            QMessageBox.information(self,"MOS detection","Import an aligned ACTIVE mask layer first")
            return
        active,ok=QInputDialog.getItem(self,"MOS crossing detector","ACTIVE mask layer:",options,0,False)
        if not ok:
            return
        with self.db() as db:
            try:
                transform = alignment_parameters(load_alignment(db, self.current_layer, active))
            except ValueError:
                transform = None
        if transform is None or any(abs(v-target) > 1e-8
                                    for v,target in zip(transform,(0,0,0,1))):
            QMessageBox.information(self, "MOS detection",
                "This detector requires pixel-aligned POLY/ACTIVE masks. "
                "Saved overlay corrections are currently supported by the viewer, MCP comparisons "
                "and via pairing, but not this mask detector.")
            return
        polarity,ok=QInputDialog.getItem(self,"POLY mask","POLY foreground:",["bright","dark"],0,False)
        if not ok:
            return
        active_polarity,ok=QInputDialog.getItem(self,"ACTIVE mask","ACTIVE foreground:",["bright","dark"],0,False)
        if not ok:
            return
        roi=self.viewer.mapToScene(self.viewer.viewport().rect()).boundingRect().intersected(
            self.viewer.pix.sceneBoundingRect())
        x,y=max(0,int(roi.left())),max(0,int(roi.top()))
        w,h=int(roi.right())-x,int(roi.bottom())-y
        if w<1 or h<1 or w*h>12_000_000:
            QMessageBox.warning(self,"MOS detection","Zoom into a region smaller than 12 MP")
            return
        try:
            proposals=detect_mos_candidates(layers[self.current_layer],layers[active],
                                            (x,y,w,h),polarity,active_polarity)
            with self.db() as db:
                ensure_mos_candidate_schema(db)
                db.executemany("""INSERT INTO mos_candidates
                  (poly_layer,active_layer,x,y,width,height,area)
                  VALUES (?,?,?,?,?,?,?)""",
                  [(self.current_layer,active,p["x"],p["y"],p["width"],p["height"],p["area"])
                   for p in proposals])
            self.show_mos_candidates()
            self.statusBar().showMessage(f"{len(proposals)} unverified POLY/ACTIVE crossing candidates")
        except Exception as exc:
            QMessageBox.warning(self,"MOS detection",str(exc))

    def review_mos(self):
        if not self.current_layer:
            return
        with self.db() as db:
            rows=list_mos_candidates(db,self.current_layer)
        if not rows:
            return
        options=[f"#{c['id']} ({c['x']:.0f},{c['y']:.0f}) {c['status']}" for c in rows]
        selected,ok=QInputDialog.getItem(self,"MOS review","Candidate:",options,0,False)
        if not ok:
            return
        status,ok=QInputDialog.getItem(self,"MOS review","Status:",["candidate","accepted","rejected"],0,False)
        if not ok:
            return
        with self.db() as db:
            db.execute("UPDATE mos_candidates SET status=? WHERE id=?",
                       (status,rows[options.index(selected)]["id"]))
        self.show_mos_candidates()

    def export_mos_candidates(self):
        if not self.current_layer:
            return
        path,_=QFileDialog.getSaveFileName(self,"Export MOS candidates",
                  str(self.project/(self.current_layer+"_mos_candidates.json")),"JSON (*.json)")
        if not path:
            return
        with self.db() as db:
            rows=list_mos_candidates(db,self.current_layer)
        with open(path,"w",encoding="utf-8") as stream:
            json.dump({"verified_transistors":False,"candidates":rows},stream,indent=2)
        self.statusBar().showMessage(f"Exported {len(rows)} MOS candidates")

    def analyze_ports(self):
        if not self.project:
            return
        with self.db() as db:
            findings=analyze_debug_interfaces(db)
        if not findings:
            QMessageBox.information(self,"Debug ports","No recognized signal labels found. Annotate points with TCK/TMS/TDI/TDO, SWCLK/SWDIO, etc.")
            return
        lines=[]
        for finding in findings:
            lines.append(f"{finding['protocol']}: {len(finding['matched_signals'])}/{len(finding['required_signals'])} required labels")
            lines.append("  Matched: "+", ".join(finding["matched_signals"]))
            lines.append("  Missing: "+(", ".join(finding["missing_signals"]) or "none"))
        QMessageBox.information(self,"Debug port hypotheses","\n".join(lines[:45])+
            "\n\nLabel-based hypotheses only; NOT confirmed port identification.")
        path,_=QFileDialog.getSaveFileName(self,"Export debug port evidence",
                        str(self.project/"debug_port_hypotheses.json"),"JSON (*.json)")
        if path:
            with open(path,"w",encoding="utf-8") as stream:
                json.dump({"verified":False,"method":"marker label matching","findings":findings},
                          stream,indent=2)

    def annotate_logic(self):
        if not self.project or not self.current_layer:
            return
        with self.db() as db:
            choices=[str(r[0]) for r in db.execute(
                "SELECT id FROM trace_candidates WHERE status='accepted' ORDER BY id")]
        if not choices:
            QMessageBox.information(self,"Logic annotation","Accept trace candidates first")
            return
        name,ok=QInputDialog.getText(self,"Logic annotation","Cell name:")
        if not ok:
            return
        kind,ok=QInputDialog.getItem(self,"Logic annotation","Cell type:",list(KINDS),0,False)
        if not ok:
            return
        pins={}
        for pin in PINS[kind]:
            chosen,ok=QInputDialog.getItem(self,"Logic annotation",f"{pin} trace ID:",choices,0,False)
            if not ok:
                return
            pins[pin]=int(chosen)
        try:
            with self.db() as db:
                add_logic_cell(db,name,kind,self.current_layer,pins)
            self.statusBar().showMessage(f"Annotated {kind} {name} (manual evidence)")
        except (ValueError,sqlite3.IntegrityError) as exc:
            QMessageBox.warning(self,"Logic annotation",str(exc))

    def analyze_logic(self):
        if not self.project:
            return
        with self.db() as db:
            result=analyze_sequential(db)
        groups=result["clock_groups"]
        chains=result["shift_register_candidates"]
        states=result["tap_state_register_candidates"]
        summary=(f"Annotated cells: {len(result['cells'])}\n"
                 f"DFF clock groups: {len(groups)}\n"
                 f"Possible shift-register chains: {len(chains)}\n"
                 f"Possible four-bit state registers: {len(states)}\n\n"
                 "A JTAG TAP is NOT verified; transition logic is not yet evaluated.")
        QMessageBox.information(self,"Sequential logic analysis",summary)
        path,_=QFileDialog.getSaveFileName(self,"Export sequential evidence",
                      str(self.project/"sequential_analysis.json"),"JSON (*.json)")
        if path:
            with open(path,"w",encoding="utf-8") as stream:
                json.dump(result,stream,indent=2)

    def update_opacity(self, value):
        if self.viewer.overlay:
            self.viewer.overlay.setOpacity(value/100)

    def pointer_mode(self):
        self.viewer.set_mouse_mode("pointer")
        self.statusBar().showMessage("Pointer mode: select annotations or drag the view; annotations are kept")

    def toggle_mark(self):
        if self.viewer.mouse_mode == "mark":
            self.pointer_mode()
        else:
            self.viewer.set_mouse_mode("mark")
            self.statusBar().showMessage("Mark point: click the image; Pointer or Esc exits without deleting annotations")

    def move_overlay_mode(self):
        if self.precision_locked():
            return
        if not self.viewer.overlay or not self.overlay_layer:
            self.pointer_mode()
            QMessageBox.information(self, "Select overlay", "Select an overlay layer first")
            return
        if self.viewer.mouse_mode == "overlay":
            self.pointer_mode()
        else:
            self.viewer.set_mouse_mode("overlay")
            self.statusBar().showMessage("Drag overlay with the hand; release saves; Esc cancels the drag")

    def save_overlay_drag(self, item, start):
        try:
            if hasattr(item, "precision_frame"):
                raise ValueError("Precision overlay is read-only")
            if not self.project or not self.current_layer or not self.overlay_layer or item is not self.viewer.overlay:
                raise ValueError("No active overlay layer pair")
            with self.db() as db:
                if not self.research.active_region:
                    save_alignment(db, self.current_layer, self.overlay_layer,
                                   item.pos().x(), item.pos().y(), item.rotation(), item.scale())
            if self.research.active_region:
                self.research.save_drag(item)
        except (sqlite3.Error, ValueError) as exc:
            item.setPos(start)
            QMessageBox.warning(self, "Overlay position not saved", str(exc))
            return
        self.statusBar().showMessage(
            f"Overlay position saved: dx={item.pos().x():.2f}, dy={item.pos().y():.2f}; "
            "rotation and scale retained")

    def closeEvent(self, event):
        self.viewer.cancel_overlay_drag()
        super().closeEvent(event)

    def add_marker(self, x, y):
        if not self.current_layer:
            return
        label, ok = QInputDialog.getText(self, "Annotation", "Label:")
        if not ok:
            return
        with self.db() as db:
            db.execute("INSERT INTO markers(layer,x,y,label) VALUES (?,?,?,?)",
                       (self.current_layer, x, y, label))
        self.viewer.draw_marker(x, y, label)

def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    if sys.argv[1:] == ["--check-installation"]:
        # Exercise the actual packaged Qt platform, database and analysis dialog.
        from tempfile import TemporaryDirectory
        from analysis_job_ui import AnalysisJobsDialog
        with TemporaryDirectory() as root:
            window.project = Path(root)
            with window.db() as db:
                ensure_project_schema(db)
            window.show()
            from assistant_ui import AssistantDialog, summary
            from assistant_plan import plan
            from project_session import ProjectSession
            import tifffile
            import numpy as np
            source = window.project / "Input"
            for name in ("poly", "m1"):
                (source / name).mkdir(parents=True)
                tifffile.imwrite(source / name / "example.tif", np.full((90, 90), 31011, np.uint16))
            assistant = AssistantDialog(window)
            discovered = plan(ProjectSession({"SILICONRE_SOURCE_ROOTS": str(source)}, desktop=True))
            assistant.preview.setHtml(summary(discovered, {}))
            assistant.show()
            app.processEvents()
            if (not assistant.isVisible() or assistant.limit.value() != 3 or not assistant.activate.isChecked()
                    or "M1" not in assistant.preview.toPlainText()):
                raise RuntimeError("The project assistant did not initialize")
            assistant.close()
            dialog = AnalysisJobsDialog(window)
            dialog.show()
            app.processEvents()
            if len(dialog.family.views) != 6 or not dialog.isVisible():
                raise RuntimeError("The cell comparison dialog failed to initialize")
            dialog.close()
            import numpy as np
            import tifffile
            import analysis_jobs as jobs
            from active_ui import ActiveDialog
            sample = np.full((120, 170), 32000, np.uint16)
            sample[40:80, 18:146] += 4
            sample[18:103, 53:59] += 12
            tifffile.imwrite(window.project / "Poly.tif", sample)
            with jobs.connection(window.project, True) as db:
                db.execute("INSERT INTO layers VALUES('Poly','Poly.tif')")
                key = jobs.enqueue(db, window.project, "active",
                                   dict(layer="Poly", rois=[[0, 0, 170, 120]], pitch=10, adaptive=True))
            jobs.run_worker(window.project)
            scanner = ActiveDialog(window, key)
            scanner.show()
            app.processEvents()
            if (not scanner.isVisible() or not scanner.report or
                    scanner.report["counts"]["transistors"] != 1 or not scanner.view.scene().items()
                    or not scanner.report["adaptive"] or not scanner.report["candidates"][0]["centerline"]
                    or not scanner.report["candidates"][0]["confidence"]):
                raise RuntimeError("The Active scanner failed the 16-bit installation test")
            scanner.close()
            from net_ui import VariantDialog
            studies = VariantDialog(window, key)
            studies.create()
            studies.show()
            app.processEvents()
            if studies.questions.rowCount() < 1 or len(studies.models) != 2 or not studies.view.roi:
                raise RuntimeError("The net variant comparison failed to initialize")
            studies.close()
            from precision_ui import PrecisionDialog
            import cv2
            texture = np.random.default_rng(42).integers(10000, 54000, size=(320, 384), dtype=np.uint16)
            texture = cv2.GaussianBlur(texture, (0, 0), 1.5)
            with jobs.connection(window.project, True) as db:
                for n, data in [("A", texture), ("B", np.roll(texture, 4, axis=1))]:
                    tifffile.imwrite(window.project / (n+".tif"), data)
                    db.execute("INSERT INTO layers VALUES(?,?)", (n, n+".tif"))
                stack_id = jobs.enqueue(db, window.project, "precision", dict(reference="A", layers=["B"], density=6))
            jobs.run_worker(window.project)
            precision = PrecisionDialog(window, stack_id)
            precision.show()
            app.processEvents()
            if not precision.activate.isEnabled() or len(precision.frames) != 4:
                raise RuntimeError("The precision stacking installation test failed")
            precision.select(stack_id)
            precision.close()
            window.select_layer("A")
            window.display_pair("B")
            app.processEvents()
            if not hasattr(window.viewer.overlay, "precision_frame"):
                raise RuntimeError("The precision overlay was not loaded")
            from multilayer_ui import MultilayerDialog
            with jobs.connection(window.project, True) as db:
                for name, rect in [("M1", (20, 50, 105, 11)), ("M2", (60, 16, 11, 80)), ("Via", (63, 53, 5, 5))]:
                    data = np.zeros_like(sample)
                    x, y, w, h = rect
                    data[y:y+h, x:x+w] = 54000
                    tifffile.imwrite(window.project / (name+".tif"), data)
                    db.execute("INSERT INTO layers VALUES(?,?)", (name, name+".tif"))
                nets_id = jobs.enqueue(db, window.project, "multilayer", dict(
                    layers=["M1", "M2"], roi=[0, 0, 170, 120], same_grid=True, via_masks=["Via"]))
            jobs.run_worker(window.project)
            nets = MultilayerDialog(window, nets_id)
            nets.show()
            app.processEvents()
            if not nets.data or nets.data["summary"]["multilayer"] != 1 or not nets.view.roi:
                raise RuntimeError("The multilayer net reconstruction test failed")
            nets.tabs.setCurrentIndex(1)
            nets.review("rejected")
            if nets.data["summary"]["multilayer"] != 0:
                raise RuntimeError("Rejected link still joins two layers")
            nets.close()
            import circuit_store
            from circuit_ui import CircuitDialog
            test = CircuitDialog(window, circuit_store.example("nand"))
            test.show()
            test.truth()
            app.processEvents()
            if ([r["values"]["Y"] for r in test.frames] != ["1","1","1","0"]
                    or not test.canvas.drawing.positions or test.samples.rowCount() != 4):
                raise RuntimeError("The interactive switch-level test failed")
            test.load(circuit_store.from_job(window.project, nets_id))
            if len(test.circuit["nets"]) != 2:
                raise RuntimeError("The multilayer circuit did not respect the rejected link")
            test.save()
            test.close()
            window.viewer.show_image(window.project / "Poly.tif")
            window.viewer.pix.close()
            window.close()
        return
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
