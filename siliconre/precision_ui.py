"""Desktop review of precision jobs and tiled display of selected transforms."""

from collections import OrderedDict
import json
from pathlib import Path
import sqlite3

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsItem,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from tiles import TiledImage, TILE, MAX_TILES
from image_regions import render_region
from analysis_job_ui import LinkedView
from stack_ui import controls, button, visible, view_image
import analysis_jobs as jobs
import precision_jobs as ps
from precision_review import preview


class PrecisionImage(TiledImage):
    """Render a read-only overlay on a virtual pyramid in the base pixel grid."""

    def __init__(self, path, frame, width, height):
        QGraphicsItem.__init__(self)
        self.filename = str(path)
        self.precision_frame = frame
        self.width, self.height = width, height
        self.vips = self.bigreader = self.source = self.display_settings = None
        self.cache = OrderedDict()
        self.levels = [(0, (width, height))]
        while max(width, height) > TILE:
            width, height = (width + 1) // 2, (height + 1) // 2
            self.levels.append((len(self.levels), (width, height)))
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemUsesExtendedStyleOption, True)

    def _tile(self, frame, col, row):
        key = frame, col, row
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        sw, sh = self.levels[frame][1]
        x, y = col * TILE, row * TILE
        w, h = min(TILE, sw - x), min(TILE, sh - y)
        dx, dy = self.width / sw, self.height / sh
        gray, valid, _ = render_region(
            Path(self.filename),
            [x * dx, y * dy, w * dx, h * dy],
            max(64, w, h),
            self.precision_frame,
        )
        buf = np.dstack([gray, gray, gray, valid.astype(np.uint8) * 255])
        im = QImage(
            buf.data, buf.shape[1], buf.shape[0], buf.strides[0], QImage.Format.Format_RGBA8888
        )
        pix = QPixmap.fromImage(im.copy()).scaled(w, h)
        self.cache[key] = pix
        if len(self.cache) > MAX_TILES:
            self.cache.popitem(last=False)
        return pix


def spin(lo, hi, value):
    q = QDoubleSpinBox() if isinstance(value, float) else QSpinBox()
    q.setRange(lo, hi)
    q.setValue(value)
    return q


def metric(v):
    return "—" if v is None else f"{v:.2f}"


class PrecisionDialog(QDialog):
    def __init__(self, window, key=""):
        super().__init__(window)
        self.window = window
        self.project = window.project
        self.setWindowTitle("Precision stacking")
        self.resize(1150, 770)
        self.report = None
        self.selection = {}
        self.roi = None
        self.key = ""
        root = QVBoxLayout(self)
        split = QSplitter()
        root.addWidget(split)
        pane = QWidget()
        split.addWidget(pane)
        left = QVBoxLayout(pane)
        left.addWidget(QLabel("<b>Registration</b>"))
        form = QFormLayout()
        left.addLayout(form)
        self.reference = QComboBox()
        self.layers = QListWidget()
        with jobs.connection(self.project) as db:
            names = [r[0] for r in db.execute("SELECT name FROM layers ORDER BY name")]
        self.reference.addItems(names)
        if window.current_layer in names:
            self.reference.setCurrentText(window.current_layer)
        form.addRow("Reference", self.reference)
        left.addWidget(QLabel("Include layers  ·  2–6 with reference"))
        for j, name in enumerate(names):
            item = QListWidgetItem(name)
            item.setCheckState(Qt.CheckState.Checked if j < 6 else Qt.CheckState.Unchecked)
            self.layers.addItem(item)
        self.layers.setMaximumHeight(140)
        left.addWidget(self.layers)
        form = QFormLayout()
        left.addLayout(form)
        self.density = spin(4, 20, 10)
        self.radius = spin(4, 64, 14)
        self.limit = spin(0, 24, 5.0)
        self.tolerance = spin(0.1, 12.0, 2.5)
        for label, widget in [
            ("Samples / axis", self.density),
            ("Search ± px", self.radius),
            ("Local limit px", self.limit),
            ("Check limit px", self.tolerance),
        ]:
            form.addRow(label, widget)
        self.focus = QCheckBox("Sample visible area more densely")
        self.focus.setToolTip(
            "Use the main viewer's visible region in addition to the complete reference."
        )
        left.addWidget(self.focus)
        self.start_button = button(left, "Calculate stack", self.start)
        self.start_button.setEnabled(len(names) >= 2)
        left.addSpacing(8)
        left.addWidget(QLabel("<b>Saved runs</b>"))
        self.runs = QComboBox()
        self.runs.setMaximumWidth(300)
        self.runs.currentIndexChanged.connect(self.choose)
        left.addWidget(self.runs)
        self.progress = QProgressBar()
        left.addWidget(self.progress)
        self.message = QLabel()
        self.message.setWordWrap(True)
        left.addWidget(self.message)
        row = controls(left)
        button(row, "Refresh", lambda: self.reload(self.key))
        self.export_button = button(row, "Export JSON…", self.export)
        left.addStretch()
        self.active = QLabel()
        self.active.setWordWrap(True)
        left.addWidget(self.active)
        self.activate = button(left, "Activate selected run", lambda: self.select(self.key))
        self.reset = button(left, "Return to manual stack", lambda: self.select(""))
        pane = QWidget()
        split.addWidget(pane)
        right = QVBoxLayout(pane)
        top = controls(right)
        self.layer = QComboBox()
        self.layer.currentIndexChanged.connect(self.draw)
        self.mode = QComboBox()
        self.mode.addItems(["Overlay", "Check error map"])
        self.mode.currentIndexChanged.connect(self.display)
        top.addWidget(self.layer)
        top.addWidget(self.mode)
        button(top, "Full image", self.full)
        button(top, "Zoom to point", self.zoom)
        top.addStretch()
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        right.addWidget(self.summary)
        views = controls(right)
        self.views = [LinkedView(), LinkedView()]
        for v, title in zip(self.views, ["Before", "Proposed"]):
            box = QVBoxLayout()
            views.addLayout(box)
            box.addWidget(QLabel("<b>" + title + "</b>"))
            box.addWidget(v)
            v.pointPicked.connect(self.pick)
            v.moved.connect(lambda view=v: self.synchronize(view))
        right.setStretchFactor(views, 1)
        self.legend = QLabel()
        self.legend.setWordWrap(True)
        right.addWidget(self.legend)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["ID", "Layer pair", "Role", "Feature", "X / Y", "Before px", "After px"]
        )
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setMaximumHeight(210)
        self.table.itemSelectionChanged.connect(self.mark)
        self.table.cellDoubleClicked.connect(lambda *_: self.zoom())
        right.addWidget(self.table)
        self.refit_button = button(right, "Recalculate without selected fit points", self.refit)
        split.setSizes([280, 850])
        self.timer = QTimer(self)
        self.timer.setInterval(850)
        self.timer.timeout.connect(self.poll)
        self.reload(key)
        self.timer.start()

    def reload(self, key=""):
        with jobs.connection(self.project) as db:
            self.selection = ps.status(db, self.project)
        s = self.selection
        name = s["job_id"][:8] or "manual"
        self.active.setText(f"Active   {name}" + ("   ·   STALE" if s["stale"] else ""))
        self.reset.setEnabled(bool(s["job_id"]))
        self.runs.blockSignals(True)
        self.runs.clear()
        runs = jobs.recent(self.project, 100, "precision")
        if key and not any(r["job_id"] == key for r in runs):
            runs.insert(0, jobs.get(self.project, key))
        for r in runs:
            j = r["job_id"]
            self.runs.addItem(f"{j[:8]}   {r['reference']}   ·   {r['status']}", j)
        self.runs.setCurrentIndex(max(0, self.runs.findData(key)))
        self.runs.blockSignals(False)
        self.choose()

    def choose(self, *_):
        self.key = self.runs.currentData() or ""
        self.report = None
        self.roi = None
        self.frames = []
        self.points = []
        self.layer.clear()
        for v in self.views:
            v.scene().clear()
            v.roi = None
        self.table.setRowCount(0)
        self.summary.setText("Calculate a proposal and review its check points before activation.")
        self.legend.clear()
        self.progress.setValue(0)
        self.message.setText(
            "Select at least two layers." if self.layers.count() < 2 else "No saved run."
        )
        for b in (self.activate, self.refit_button, self.export_button):
            b.setEnabled(False)
        self.poll()

    def poll(self):
        if not self.key or self.report:
            return
        try:
            r = jobs.get(self.project, self.key)
            self.progress.setValue(round(r["percent"]))
            self.message.setText(r.get("error") or r["message"])
            self.runs.setItemText(
                self.runs.currentIndex(), f"{self.key[:8]}   {r['reference']}   ·   {r['status']}"
            )
            if r["status"] != "completed":
                return
            with jobs.connection(self.project) as db:
                self.report, self.opts = ps.load(db, self.key)
                self.export_button.setEnabled(True)
                ps.validate(db, self.project, self.opts)
            s = self.report["summary"]
            self.activate.setEnabled(s["ready"] and self.selection["job_id"] != self.key)
            self.refit_button.setEnabled(True)
            self.message.setText(
                "Passed checks. Inspect before use." if s["ready"] else " · ".join(s["issues"][:3])
            )
            self.layer.addItems(s["layers"][1:])
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.message.setText(str(exc))

    def start(self):
        reference = self.reference.currentText()
        selected = [
            self.layers.item(i).text()
            for i in range(self.layers.count())
            if self.layers.item(i).checkState() == Qt.CheckState.Checked
        ]
        if self.focus.isChecked() and reference != self.window.current_layer:
            raise ValueError("Select the reference in the main window for visible-area sampling")
        job = jobs.submit(
            self.project,
            "precision",
            reference=reference,
            layers=selected,
            density=self.density.value(),
            radius=self.radius.value(),
            limit=self.limit.value(),
            tolerance=self.tolerance.value(),
            focus=visible(self.window, reference) if self.focus.isChecked() else None,
        )
        self.reload(job["job_id"])

    def draw(self, *_):
        layer = self.layer.currentText()
        if not self.report or not layer:
            return
        try:
            self.meta, self.frames = preview(self.project, self.key, layer, self.roi)
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.message.setText(str(exc))
            self.activate.setEnabled(False)
            return
        s = self.report["summary"]
        q = s["per_layer"][layer]
        self.summary.setText(
            f"{s['reference']} reference   ·   {s['mode']}   ·   {s['fit_points']} fit points in stack   ·   "
            f"{q['after']['count']} checks involving {layer}     |     RMS {metric(q['before']['rms'])} → {metric(q['after']['rms'])} px"
            f"   ·   P95 {metric(q['before']['p95'])} → {metric(q['after']['p95'])} px"
        )
        pairs = [p for p in s["pair_checks"] if layer in p["pair"]]
        self.summary.setToolTip(
            "\n".join(
                " / ".join(p["pair"])
                + f"   P95 {metric(p['before']['p95'])} → {metric(p['after']['p95'])} px"
                for p in pairs
            )
        )
        self.points = sorted(
            (p for p in self.report["points"] if layer in p["pair"]),
            key=lambda p: (p["role"] != "check", -p["after"]),
        )
        self.table.setRowCount(len(self.points))
        for row, p in enumerate(self.points):
            values = [
                p["id"][:15],
                " ↔ ".join(p["pair"]),
                p["role"],
                p["method"],
                "%.1f / %.1f" % tuple(p["at"]),
                metric(p["before"]),
                metric(p["after"]),
            ]
            for col, value in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(value))
        self.display()

    def display(self, *_):
        if not self.frames:
            return
        maps = self.mode.currentIndex() == 1
        for v, (_, img, mask) in zip(self.views, self.frames[2 if maps else 0 :]):
            view_image(v, img, mask, self.meta["roi"])
        t = self.meta["legend_px"]["red_at_or_above"]
        self.legend.setText(
            f"Max check error per bin across pairs   ·   Teal 0   ·   Amber {t / 2:g}   ·   Red ≥ {t:g} px   ·   Slate unmeasured"
            if maps
            else "Red reference   ·   Cyan overlay   ·   Click to locate the nearest match, double-click a row to compare at full resolution."
        )
        self.mark()

    def synchronize(self, source):
        other = self.views[1] if source is self.views[0] else self.views[0]
        other.auto_fit = False
        other.setTransform(source.transform())
        other.centerOn(source.mapToScene(source.viewport().rect().center()))

    def pick(self, x, y):
        if self.points:
            self.table.selectRow(
                min(
                    range(len(self.points)),
                    key=lambda i: np.linalg.norm(np.asarray(self.points[i]["at"]) - [x, y]),
                )
            )

    def mark(self):
        i = self.table.currentRow()
        if not self.frames or not 0 <= i < len(self.points):
            return
        p = self.points[i]
        for v in self.views:
            v.clear_marks()
            v.mark(p["at"], p["id"][:10], p["role"] == "check")

    def full(self):
        self.roi = None
        self.draw()

    def zoom(self):
        i = self.table.currentRow()
        if not 0 <= i < len(self.points):
            return
        center = self.points[i]["at"]
        size = self.opts["size"]
        side = [min(192, n) for n in size]
        self.roi = [
            max(0, min(n - w, round(c - w / 2))) for c, w, n in zip(center, side, size)
        ] + side
        self.draw()

    def refit(self):
        ids = [self.points[i.row()]["id"] for i in self.table.selectionModel().selectedRows()]
        key = ps.refit(self.project, self.key, ids)["job_id"]
        self.reload(key)

    def select(self, key):
        ps.select(self.project, key, self.selection["revision"])
        if self.window.overlay_layer and not self.window.research.active_region:
            self.window.research.global_overlay()
        self.reload(self.key)

    def export(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export registration", f"stack-{self.key[:8]}.json", "JSON (*.json)"
        )
        if path:
            Path(path).write_text(
                json.dumps(
                    dict(self.report, job_id=self.key, settings=self.opts),
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

    def done(self, result):
        self.timer.stop()
        super().done(result)
