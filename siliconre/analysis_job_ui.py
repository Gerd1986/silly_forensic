"""Project analysis queue and synchronized cell inspection for the desktop."""

import json
import sqlite3

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QSpinBox,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
import analysis_jobs as jobs
import family_scan as family
from pairing_ui import SourceView
from stack_tools import state
from stack_ui import button, controls, visible, view_image


def number(low, high, value):
    field = QSpinBox()
    field.setRange(low, high)
    field.setValue(value)
    return field


class LinkedView(SourceView):
    moved = Signal()

    def wheelEvent(self, event):
        super().wheelEvent(event)
        self.moved.emit()

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        if self._press is not None:
            self.moved.emit()


class FamilyView(QWidget):
    def __init__(self, project):
        super().__init__()
        self.project = project
        self.data = None
        self.key = None
        root = QVBoxLayout(self)
        row = controls(root)
        self.member = QComboBox()
        self.mode = QComboBox()
        self.mode.addItems(family.MODES)
        self.stat = QComboBox()
        self.stat.addItems(("median", "mean", "mad", "count", "fine", "broad"))
        for title, box in (
            ("Member", self.member),
            ("Contrast", self.mode),
            ("Family map", self.stat),
        ):
            row.addWidget(QLabel(title))
            row.addWidget(box, 1)
        button(row, "Fit all", self.fit)
        button(row, "Export measurements…", self.export)
        self.member.currentIndexChanged.connect(self.load)
        self.mode.currentIndexChanged.connect(self.draw)
        self.stat.currentIndexChanged.connect(self.draw)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        root.addWidget(self.summary)
        grid = QGridLayout()
        root.addLayout(grid, 1)
        self.views = []
        self.titles = []
        for i in range(6):
            title = QLabel()
            view = LinkedView()
            view.setMinimumSize(150, 130)
            view.setBackgroundBrush(Qt.GlobalColor.black)
            view.moved.connect(lambda v=view: self.synchronize(v))
            view.pointPicked.connect(self.pick)
            grid.addWidget(title, (i // 3) * 2, i % 3)
            grid.addWidget(view, (i // 3) * 2 + 1, i % 3)
            grid.setColumnStretch(i % 3, 1)
            grid.setRowStretch((i // 3) * 2 + 1, 1)
            self.views.append(view)
            self.titles.append(title)
        self.values = QLabel()
        self.values.setWordWrap(True)
        root.addWidget(self.values)

    def synchronize(self, source):
        center = source.mapToScene(source.viewport().rect().center())
        for view in self.views:
            if view is not source:
                view.auto_fit = False
                view.setTransform(source.transform())
                view.centerOn(center)

    def fit(self):
        for view in self.views:
            view.auto_fit = True
            view.fitInView(view.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def show_job(self, key):
        row = jobs.get(self.project, key)
        self.member.blockSignals(True)
        self.member.clear()
        for i, cell in enumerate(row["result"]["cells"]):
            self.member.addItem(
                f"{i + 1}   {cell['orientation']}   {cell['roi'][:2]}   {cell['status']}"
            )
        self.member.blockSignals(False)
        self.key = key
        self.load()

    def load(self, *_):
        if self.key and self.member.currentIndex() >= 0:
            try:
                self.data = jobs.family_data(self.project, self.key, self.member.currentIndex())
                self.draw()
            except (OSError, ValueError, sqlite3.Error) as exc:
                self.data = None
                self.summary.setText(str(exc))
                for view in self.views:
                    view.scene().clear()

    def draw(self, *_):
        if not self.data:
            return
        plan, result, summary, sample, index = self.data
        _, frames = family.preview(*self.data, self.mode.currentText(), self.stat.currentText())
        h, w = sample["raw"].shape
        for title, view, (label, image, mask) in zip(self.titles, self.views, frames):
            title.setText(label)
            view_image(view, image, mask, [0, 0, w, h])
        cell = result["cells"][index]
        self.summary.setText(
            f"{plan['layer']}   •   {plan['bits']}-bit   •   {len(result['cells'])} cells   •   "
            f"Offset {cell['offset']} px   •   {100 * result['coverage']:.1f}% majority coverage   •   {result['review_count']} green review points. "
            "Amber points lack repetition or a localized response. Check original layers before labeling."
        )
        self.values.setText(
            "Click a pixel to compare registered values. Drag or use the wheel in any view."
        )
        self.fit()

    def pick(self, x, y):
        if not self.data:
            return
        plan, _, arrays, sample, index = self.data
        u, v = int(x), int(y)
        for view in self.views:
            view.clear_marks()
            view.mark([u + 0.5, v + 0.5], "", True)
        px, py = family.source_point(plan, plan["members"][index], u, v)
        raw = f"{sample['raw'][v, u]:.2f}" if sample["valid"][v, u] else "masked"
        values = "   •   ".join(
            f"{key} {arrays[key][v, u]:.2f}" for key in ("median", "mean", "mad")
        )
        if not arrays["valid"][v, u]:
            values = "Insufficient coverage"
        self.values.setText(
            f"{plan['layer']} ({px:.2f}, {py:.2f})   •   member {raw}   •   "
            f"n = {arrays['count'][v, u]}   •   {values}"
        )

    def export(self):
        if not self.data:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export family measurements",
            "family-" + self.key[:8] + ".npz",
            "NumPy archive (*.npz)",
        )
        if path:
            import numpy as np

            plan, result, arrays, _, _ = self.data
            with open(path, "wb") as stream:
                np.savez_compressed(
                    stream, **arrays, plan=json.dumps(plan), report=json.dumps(result)
                )


class AnalysisJobsDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.project = window.project
        self.resize(1120, 715)
        self.setWindowTitle("Cell scanner and background jobs")
        root = QVBoxLayout(self)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs)
        panel = QWidget()
        self.tabs.addTab(panel, "Project jobs")
        self.family = FamilyView(self.project)
        self.tabs.addTab(self.family, "Cell comparison")
        self.tabs.setTabEnabled(1, False)
        layout = QVBoxLayout(panel)
        split = QSplitter()
        layout.addWidget(split)
        settings = QWidget()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(settings)
        scroll.setMinimumWidth(310)
        split.addWidget(scroll)
        left = QVBoxLayout(settings)
        left.setContentsMargins(6, 6, 6, 6)
        search = QGroupBox("1   Find repeated cells")
        left.addWidget(search)
        form = QFormLayout(search)
        self.template = QComboBox()
        self.score = QDoubleSpinBox()
        self.score.setRange(0.01, 1.0)
        self.score.setValue(0.85)
        self.local = QCheckBox("Only visible reference area")
        form.addRow("Template", self.template)
        form.addRow("Min. score", self.score)
        form.addRow(self.local)
        self.scan_button = button(form, "Queue cell search", self.start_search)
        hint = QLabel("Create a template in Layers → Layer stack and cell library.")
        hint.setWordWrap(True)
        form.addRow(hint)
        group = QGroupBox("2   Compare a cell family")
        left.addWidget(group)
        form = QFormLayout(group)
        self.search = QComboBox()
        self.layer = QComboBox()
        self.overlay = QComboBox()
        self.limit = number(2, 64, 32)
        self.pitch = number(4, 128, 22)
        self.margin = number(0, 20, 0)
        self.contact = number(0, 65535, 0)
        self.contact.setSpecialValueText("Default")
        self.refine = number(0, 16, 0)
        self.refine.setSpecialValueText("Off")
        self.contact.setToolTip(
            "Exclude pixels at or above this native value. Default masks saturated pixels only when a margin is set."
        )
        self.delta = QDoubleSpinBox()
        self.delta.setRange(0.01, 65535)
        self.delta.setValue(2.0)
        self.confirmed = QCheckBox("Only confirmed hits")
        for label, field in (
            ("Finished search", self.search),
            ("Measure", self.layer),
            ("Overlay", self.overlay),
            ("Max. cells", self.limit),
            ("Pitch (px)", self.pitch),
            ("Refine ± (px)", self.refine),
            ("Mask from (DN)", self.contact),
            ("Mask margin (px)", self.margin),
            ("Min. contrast (DN)", self.delta),
        ):
            form.addRow(label, field)
        self.margin.setToolTip(
            "Extra pixels around bright regions. Set both mask controls to zero to disable."
        )
        form.addRow(self.confirmed)
        self.compare_button = button(form, "Queue family analysis", self.start_family)
        button(left, "Histogram of visible area", self.histogram)
        left.addStretch()
        results = QWidget()
        split.addWidget(results)
        split.setStretchFactor(1, 1)
        split.setSizes([335, 755])
        right = QVBoxLayout(results)
        right.setContentsMargins(4, 0, 0, 0)
        row = controls(right)
        row.addWidget(QLabel("Saved jobs in " + self.project.name), 1)
        button(row, "Refresh", self.refresh)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Job", "Type", "Layer / template", "Status", "Progress"]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.itemSelectionChanged.connect(self.describe)
        self.table.cellDoubleClicked.connect(lambda *_: self.open_button.click())
        right.addWidget(self.table, 2)
        row = controls(right)
        self.actions = {
            kind: button(row, label, lambda a=kind: self.change(a))
            for kind, label in (
                ("pause", "Pause"),
                ("resume", "Resume / restart"),
                ("cancel", "Cancel job"),
            )
        }
        self.open_button = button(row, "Open comparison", self.open_family)
        self.description = QPlainTextEdit()
        self.description.setReadOnly(True)
        right.addWidget(self.description, 1)
        self.status = QLabel(
            "For work across MCP disconnects, keep this project open in SiliconRE or run SiliconRE-Worker.cmd."
        )
        self.status.setWordWrap(True)
        right.addWidget(self.status)
        self.timer = QTimer(self)
        self.timer.setInterval(1800)
        self.timer.timeout.connect(self.poll)
        self.rows = []
        self.refresh()
        self.timer.start()

    def poll(self):
        if self.tabs.currentIndex() != 0:
            return
        try:
            self.refresh()
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.status.setText(str(exc))

    def combos(self, box, pairs, default=None):
        value = box.currentData() if box.count() else default
        if pairs == [(box.itemText(i), box.itemData(i)) for i in range(box.count())]:
            return
        box.clear()
        for name, data in pairs:
            box.addItem(name, data)
        if pairs:
            box.setCurrentIndex(max(0, box.findData(value)))

    def current(self):
        i = self.table.currentRow()
        return self.rows[i] if 0 <= i < len(self.rows) else None

    def refresh(self, key=None):
        old = self.current()
        key = key or (old and old["job_id"])
        with jobs.connection(self.project) as db:
            data = state(db)
        self.templates = {t["id"]: t for t in data["templates"]}
        self.combos(self.template, [(t["name"], t["id"]) for t in data["templates"]])
        self.combos(
            self.search,
            [
                (
                    self.templates.get(s["template_id"], {}).get("name", "?") + " / " + s["id"][:8],
                    s["id"],
                )
                for s in data["searches"]
                if s["status"] == "complete"
            ],
        )
        layers = [(name, name) for name in data["layers"]]
        self.combos(self.layer, layers, self.window.current_layer)
        self.combos(self.overlay, [("None", "")] + layers)
        self.compare_button.setEnabled(self.search.count() > 0)
        self.scan_button.setEnabled(self.template.count() > 0)
        records = jobs.recent(self.project, 100)
        if records == self.rows and old:
            return
        self.rows = records
        self.table.blockSignals(True)
        self.table.setRowCount(len(records))
        idx = 0
        for i, r in enumerate(records):
            if r["job_id"] == key:
                idx = i
            target = r.get("layer") or r.get("reference") or self.templates.get(r.get("template_id"), {}).get("name", "")
            for j, strval in enumerate(
                (r["job_id"][:8], r["kind"], target, r["status"], f"{r['percent']:.1f}%")
            ):
                item = QTableWidgetItem(strval)
                item.setToolTip(r["job_id"])
                self.table.setItem(i, j, item)
        if records:
            self.table.selectRow(idx)
        self.table.blockSignals(False)
        self.describe()

    def describe(self):
        r = self.current()
        status = r["status"] if r else ""
        self.actions["pause"].setEnabled(status in ("running", "queued"))
        self.actions["resume"].setEnabled(status in ("paused", "failed", "running", "queued"))
        self.actions["cancel"].setEnabled(status in ("paused", "failed", "running", "queued"))
        assistant = bool(r and r["kind"] == "assistant")
        active = bool(r and r["kind"] == "active")
        precision = bool(r and r["kind"] == "precision")
        multilayer = bool(r and r["kind"] == "multilayer")
        self.open_button.setText("Open assistant" if assistant else "Open nets" if multilayer else "Open stack" if precision else "Open detection" if active else "Open comparison")
        self.open_button.setEnabled(bool(assistant or (active and r["done"]) or
                                         (status == "completed" and r and r["kind"] in ("precision", "consensus", "multilayer"))))
        if not r:
            self.description.setPlainText(
                "No saved jobs. Start a search or a histogram, or open a project with jobs."
            )
            return
        desc = [r["message"], f"{r['done']} / {r['total']}   •   {r['job_id']}"]
        if r["error"]:
            desc.append(r["error"])
        result = r.get("result")
        if result and r["kind"] == "consensus":
            desc.append(
                f"{result['members']} cells · {result['coverage']:.1%} majority coverage · "
                f"{result['review_count']} localized transitions for review"
            )
            desc.append(
                "Open comparison to inspect the synchronized images and export measurements."
            )
        elif result and r["kind"] == "multilayer":
            desc.append(f"Initial draft · {result['nets']} nets · {result['multilayer']} spanning layers · {result['devices']} devices")
            desc.append("Open nets to see the current review state and inspect contacts.")
        elif result and r["kind"] == "precision":
            desc.append(f"{result['fit_points']} fit points · {result['check_points']} checks · {result['mode']}")
            desc.extend(result["issues"][:4])
        elif result and r["kind"] == "active":
            desc.append(
                f"{result['regions']} regions · {result['active']} OD candidates · "
                f"{result['transistors']} transistor candidates · {result['wells']} well regions"
            )
            desc.append("Open detection to inspect masks, select candidates and review evidence.")
        elif result and r["kind"] == "scan":
            row = self.search.findData(r["search_id"])
            if row >= 0:
                self.search.setCurrentIndex(row)
            desc.append(
                f"{result['hits']} matches · score threshold {result['threshold']:.3f} · "
                f"reference area {result['roi']}"
            )
            desc.append("Search ID  " + r["search_id"])
        elif result and r["kind"] == "stitch":
            desc.append(f"{result['size']} · {result['review_required_edges']} seams for review")
            desc.append(result["image"])
        elif result:
            desc.append(
                f"{result['regions']} regions · {result['bits']} bit · {result['bins']} bins"
            )
        if r["kind"] == "histogram" and r["done"]:
            try:
                first = jobs.histogram_page(self.project, r["job_id"], limit=1)
                values = first["statistics"]
                desc.append(f"First region {first['roi']} · {values['count']} pixels")
                desc.append(
                    f"Min {values['minimum']}    Mean {values['mean']:.2f}    "
                    f"Max {values['maximum']}    Std. dev. {values['std']:.2f}"
                )
            except (OSError, sqlite3.Error, ValueError) as exc:
                desc.append(str(exc))
        self.description.setPlainText("\n".join(desc))

    def start_search(self):
        t = self.templates[self.template.currentData()]
        roi = None
        if self.local.isChecked():
            if self.window.current_layer != t["reference"]:
                raise ValueError("Select the template reference layer in the main window")
            roi = visible(self.window, t["reference"])
        r = jobs.submit(
            self.project, "scan", template_id=t["id"], threshold=self.score.value(), roi=roi
        )
        self.refresh(r["job_id"])

    def start_family(self):
        r = jobs.submit(
            self.project,
            "consensus",
            layer=self.layer.currentData(),
            overlay=self.overlay.currentData(),
            search_id=self.search.currentData(),
            limit=self.limit.value(),
            pitch=self.pitch.value(),
            margin=self.margin.value(),
            contact_level=self.contact.value(),
            refine_px=self.refine.value(),
            min_delta=self.delta.value(),
            confirmed_only=self.confirmed.isChecked(),
        )
        self.refresh(r["job_id"])

    def histogram(self):
        if not self.window.current_layer or self.window.viewer.pix is None:
            raise ValueError("Select a layer in the main viewer first")
        layer = self.window.current_layer
        r = jobs.submit(self.project, "histogram", layer=layer, rois=[visible(self.window, layer)])
        self.refresh(r["job_id"])

    def change(self, action):
        row = self.current()
        if row:
            jobs.control(self.project, row["job_id"], action)
            self.refresh()

    def open_family(self):
        row = self.current()
        if row["kind"] == "assistant":
            self.window.open_assistant(row["job_id"])
            return
        if row["kind"] == "multilayer":
            self.window.open_multilayer(row["job_id"])
            return
        if row["kind"] == "precision":
            self.window.open_precision(row["job_id"])
            return
        if row["kind"] == "active":
            self.window.open_active_scanner(row["job_id"])
            return
        self.tabs.setTabEnabled(1, True)
        self.tabs.setCurrentIndex(1)
        self.family.show_job(row["job_id"])

    def done(self, result):
        self.timer.stop()
        super().done(result)
