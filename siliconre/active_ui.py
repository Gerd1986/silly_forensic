"""Desktop Active scanner. Scans are project jobs, reviews are research records."""

import json
from pathlib import Path
import sqlite3

import cv2
import numpy as np
from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
import active_detection as detector
import active_scan as scan
import analysis_jobs as jobs
from image_regions import png_bytes
from pairing_ui import SourceView
from stack_ui import button, controls, visible
from active_review_ui import TrainingDialog, model_details, optical_scores


def combo(names):
    box = QComboBox()
    box.addItems(names)
    box.setMinimumContentsLength(8)
    box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    return box


def number(low, high, value):
    field = QSpinBox()
    field.setRange(low, high)
    field.setValue(value)
    return field


def panel(layout, title):
    group = QGroupBox(title)
    layout.addWidget(group)
    form = QFormLayout(group)
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    return form


DIAGNOSTICS = {
    "Finger groups": "finger_groups",
    "Merged regions": "merged_regions",
    "Rejected": "rejections",
}


def diagnostic_item(raw, category):
    """Provide display geometry without turning a diagnostic into reviewable evidence."""
    x, y, w, h = raw["box"]
    return dict(
        raw,
        diagnostic=category,
        center=[x + w / 2, y + h / 2],
        outline=detector.bounds(x, y, w, h),
        area_px=w * h,
    )


class ActiveDialog(QDialog):
    def __init__(self, window, key=""):
        super().__init__(window)
        self.window = window
        self.project = window.project
        self.report = None
        self.maps = None
        self.resize(1210, 650)
        self.setWindowTitle("Active and transistor scanner")
        root = QVBoxLayout(self)
        top = controls(root)
        top.addWidget(QLabel("Scan"))
        self.jobs = combo([])
        self.jobs.setToolTip("Saved scans in this project")
        top.addWidget(self.jobs, 1)
        button(top, "Reload", self.reload)
        top.addWidget(QLabel("Region"))
        self.index = number(1, 1, 1)
        top.addWidget(self.index)
        self.progress = QLabel("No saved scan")
        top.addWidget(self.progress)
        self.multilayer_button = button(top, "Multilayer…", self.open_multilayer)
        self.multilayer_button.setToolTip("Multilayer nets")
        self.simulate_button = button(top, "Simulate…", self.simulate)
        self.variants_button = button(top, "Variants…", self.open_variants)
        self.variants_button.setToolTip("Net variants")
        self.export_button = button(top, "Export…", self.export)
        self.export_button.setToolTip("Export current region")
        split = QSplitter()
        root.addWidget(split, 1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(284)
        prefs = QWidget()
        scroll.setWidget(prefs)
        sidebar = QWidget()
        fixed = QVBoxLayout(sidebar)
        fixed.setContentsMargins(0, 0, 0, 0)
        fixed.addWidget(scroll)
        split.addWidget(sidebar)
        left = QVBoxLayout(prefs)
        left.setContentsMargins(2, 2, 6, 2)
        with jobs.connection(self.project) as db:
            names = [a[0] for a in db.execute("SELECT name FROM layers ORDER BY name")]
        form = panel(left, "New scan")
        self.poly = combo(names)
        self.poly.setCurrentText(
            next((n for n in names if n.lower() == "poly"), window.current_layer or "")
        )
        form.addRow("Poly source", self.poly)
        self.family = combo([])
        self.family.addItem("Image region", "")
        for r in jobs.recent(self.project, 100, "consensus"):
            if r["status"] == "completed":
                self.family.addItem(f"Median · {r['layer']} · {r['job_id'][:8]}", r["job_id"])
        form.addRow("Input", self.family)
        self.coords = []
        for i, k in enumerate(("X", "Y", "Width", "Height")):
            field = number(0, 1000000000, 0) if i < 2 else number(1, 1536, 256)
            form.addRow(k, field)
            self.coords.append(field)
        self.use_view = button(left, "Use visible area", self.set_region)
        self.use_view.setToolTip("Center on the visible area, up to 1536 px per dimension.")
        self.use_view.setEnabled(bool(names))
        form = panel(left, "Registered masks")
        self.aux = []
        for label, default in (
            ("Active", "Infer from Poly"),
            ("Contacts", "Find spots"),
            ("N-well", "No mask"),
        ):
            field = combo([])
            field.addItem(default, "")
            for n in names:
                field.addItem(n, n)
            self.aux.append(field)
            form.addRow(label, field)
        self.same = QCheckBox("Identical grids")
        self.same.setToolTip(
            "Explicitly ignore saved alignments for same-size, pre-registered masks"
        )
        form.addRow(self.same)
        form = panel(left, "Detection")
        self.adaptive = QCheckBox("Local thresholds")
        self.adaptive.setChecked(True)
        self.adaptive.setToolTip(
            "Estimate local intensity levels where a fixed cutoff is not set. "
            "Clear for the conventional threshold method."
        )
        form.addRow(self.adaptive)
        self.use_model = QCheckBox("Use local model")
        self.use_model.setToolTip("Apply the saved project model to this new scan.")
        form.addRow(self.use_model)
        self.model_button = button(fixed, "Local model…", self.open_model)
        self.pitch = number(4, 128, 22)
        self.pitch.setToolTip("Distance from a Poly line to each comparison flank")
        form.addRow("Flank offset (px)", self.pitch)
        self.area = number(0, 1536**2, 0)
        self.area.setSpecialValueText("Auto")
        form.addRow("Min. OD (px²)", self.area)
        self.delta = QDoubleSpinBox()
        self.delta.setRange(0.01, 65535)
        self.delta.setValue(2.0)
        form.addRow("Min. contrast", self.delta)
        self.signs = []
        self.levels = []
        for name in ("Poly", "Active", "Contacts", "N-well"):
            field = combo(["auto", "bright", "dark"])
            if len(self.signs) > 1:
                field.setCurrentText("bright")
            form.addRow(name + " sign", field)
            self.signs.append(field)
            if len(self.signs) <= 2:
                cutoff = number(-1, 65535, -1)
                cutoff.setSpecialValueText("Auto")
                self.levels.append(cutoff)
                form.addRow(name + " level", cutoff)
        left.addStretch()
        self.start_button = button(fixed, "Run detection", self.start)
        self.start_button.setEnabled(bool(names))
        self.start_button.setAutoDefault(False)
        self.start_button.setMinimumHeight(34)

        canvas = QWidget()
        split.addWidget(canvas)
        middle = QVBoxLayout(canvas)
        row = controls(middle)
        self.base = combo(["Poly image", "OD field", "Poly only", "OD field only"])
        row.addWidget(self.base, 1)
        button(row, "Fit", self.fit)
        button(row, "Zoom to selection", self.zoom)
        self.toggles = {}
        row = controls(middle)
        for i, (k, rgb) in enumerate(detector.COLORS.items()):
            if i == 4:
                row = controls(middle)
            box = QCheckBox(
                {"transistors": "Gates", "contacts": "Contacts"}.get(k, k.title())
            )
            color = QColor(*rgb).name()
            box.setStyleSheet(
                "QCheckBox {border-bottom: 3px solid " + color + "; padding-bottom: 3px}"
            )
            box.setChecked(k not in ("merged", "rejected"))
            row.addWidget(box)
            self.toggles[k] = box
            box.toggled.connect(self.draw)
        self.centerline = QCheckBox("Centerline")
        self.centerline.setToolTip("Show measured Poly centerlines for the selected item.")
        self.centerline.setChecked(True)
        row.addWidget(self.centerline)
        self.centerline.toggled.connect(self.mark)
        self.view = SourceView()
        self.view.setStyleSheet("background: #151c26")
        self.view.pointPicked.connect(self.pick)
        middle.addWidget(self.view, 1)
        self.caption = QLabel(
            "Select a Poly region or a finished family. Results stay in the project."
        )
        self.caption.setWordWrap(True)
        self.caption.setTextFormat(Qt.TextFormat.PlainText)
        middle.addWidget(self.caption)
        self.warning = QLabel()
        self.warning.setTextFormat(Qt.TextFormat.PlainText)
        self.warning.setWordWrap(True)
        middle.addWidget(self.warning)
        review = QWidget()
        split.addWidget(review)
        right = QVBoxLayout(review)
        self.results = QLabel("Image candidates")
        right.addWidget(self.results)
        self.filter = combo(["All", "Transistor", "Active", "Well", *DIAGNOSTICS])
        right.addWidget(self.filter)
        self.reason = combo([])
        self.reason.hide()
        right.addWidget(self.reason)
        self.displayed = []
        self.items = QListWidget()
        right.addWidget(self.items, 1)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        right.addWidget(self.details, 2)
        self.evidence = QWidget()
        evidence = QVBoxLayout(self.evidence)
        evidence.setContentsMargins(0, 0, 0, 0)
        evidence.addWidget(QLabel("Research evidence"))
        self.status = combo(["candidate", "confirmed", "rejected"])
        self.note = QLineEdit()
        self.note.setPlaceholderText("Note required for a decision")
        evidence.addWidget(self.status)
        evidence.addWidget(self.note)
        self.save_button = button(evidence, "Save selected evidence", self.save)
        right.addWidget(self.evidence)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        right.addWidget(self.hint)
        split.setSizes([290, 635, 295])
        split.setStretchFactor(1, 1)

        self.base.currentIndexChanged.connect(self.draw)
        self.family.currentIndexChanged.connect(self.source)
        self.poly.currentIndexChanged.connect(self.set_region)
        self.filter.currentIndexChanged.connect(self.populate)
        self.reason.currentIndexChanged.connect(self.populate)
        self.items.currentRowChanged.connect(self.select)
        self.jobs.currentIndexChanged.connect(self.changed)
        self.index.valueChanged.connect(self.changed)
        self.timer = QTimer(self)
        self.timer.setInterval(850)
        self.timer.timeout.connect(self.poll)
        if names:
            self.set_region()
        self.reload(key)

    def open_model(self):
        dialog = TrainingDialog(self, self.project)
        dialog.exec()
        dialog.deleteLater()

    def set_region(self):
        if not self.poly.currentText():
            return
        try:
            x, y, w, h = visible(self.window, self.poly.currentText())
            for f, value in zip(
                self.coords, (x + max(0, w - 1536) // 2, y + max(0, h - 1536) // 2, w, h)
            ):
                f.setValue(value)
        except (OSError, ValueError, sqlite3.Error) as e:
            self.warning.setText(str(e))

    def source(self, *_):
        manual = not self.family.currentData()
        for f in [self.use_view, self.poly, *self.coords]:
            f.setEnabled(manual)
        if not manual:
            self.poly.setCurrentText(jobs.get(self.project, self.family.currentData())["layer"])

    def start(self):
        f = self.family.currentData()
        active, contacts, wells = [c.currentData() for c in self.aux]
        signs = [c.currentText() for c in self.signs]
        levels = [c.value() if c.value() >= 0 else None for c in self.levels]
        job = jobs.submit(
            self.project,
            "active",
            layer=self.poly.currentText(),
            family_job_id=f,
            rois=None if f else [[c.value() for c in self.coords]],
            active_layer=active,
            contact_layer=contacts,
            well_layer=wells,
            same_grid=self.same.isChecked(),
            pitch=self.pitch.value(),
            min_area=self.area.value(),
            min_delta=self.delta.value(),
            poly_polarity=signs[0],
            active_polarity=signs[1],
            contact_polarity=signs[2],
            well_polarity=signs[3],
            poly_level=levels[0],
            active_level=levels[1],
            adaptive=self.adaptive.isChecked(),
            use_model=self.use_model.isChecked(),
        )
        self.reload(job["job_id"])

    def reload(self, key=""):
        current = key or self.jobs.currentData()
        history = jobs.recent(self.project, 100, "active")
        self.jobs.blockSignals(True)
        self.jobs.clear()
        for r in history:
            label = f"{r['job_id'][:8]}   ·   {r['layer']}   ·   {r['created_at'][:16].replace('T', ' ')} UTC"
            self.jobs.addItem(label, r["job_id"])
        if current:
            if self.jobs.findData(current) < 0:
                self.jobs.addItem(current[:8], current)
            self.jobs.setCurrentIndex(self.jobs.findData(current))
        self.jobs.blockSignals(False)
        self.changed()

    def changed(self, *_):
        self.report = self.maps = None
        self.timer.stop()
        self.view.scene().clear()
        self.view.roi = None
        self.caption.setToolTip("")
        self.reason.blockSignals(True)
        self.reason.clear()
        self.reason.blockSignals(False)
        self.results.setText("Image candidates")
        self.populate()
        self.select()
        self.warning.clear()
        self.multilayer_button.setEnabled(False)
        self.simulate_button.setEnabled(False)
        self.variants_button.setEnabled(False)
        self.export_button.setEnabled(False)
        if self.sender() is not self.index:
            self.index.blockSignals(True)
            self.index.setValue(1)
            self.index.blockSignals(False)
        if self.jobs.currentData():
            self.caption.setText("Waiting for a saved region…")
            self.poll()

    def poll(self):
        try:
            key = self.jobs.currentData()
            r = jobs.get(self.project, key)
            self.index.setMaximum(max(1, r["done"]))
            self.progress.setText(f"{r['status']}   {r['done']} / {r['total']}")
            if r["status"] in ("running", "queued"):
                self.timer.start()
            else:
                self.timer.stop()
            if r["done"] and self.report is None:
                self.report, self.maps = scan.read(self.project, key, self.index.value() - 1)
                self.multilayer_button.setEnabled(not self.report.get("stale"))
                self.simulate_button.setEnabled(not self.report.get("stale"))
                self.variants_button.setEnabled(True)
                self.export_button.setEnabled(True)
                self.about()
                self.draw()
                self.populate()
            if r["error"]:
                self.warning.setText(r["error"])
        except (OSError, ValueError, sqlite3.Error) as e:
            self.timer.stop()
            self.warning.setText(str(e))

    def about(self):
        r = self.report
        n = r["counts"]
        od, poly = r["active_threshold"], r["poly_detection"]
        counts = r.get("rejection_counts", {})
        self.reason.blockSignals(True)
        self.reason.clear()
        self.reason.addItem("All reasons", "")
        for name, count in sorted(counts.items()):
            self.reason.addItem(f"{name.replace('_', ' ')}  ·  {count}", name)
        self.reason.blockSignals(False)
        for name, toggle in self.toggles.items():
            toggle.setEnabled(name in self.maps)
        self.caption.setToolTip(model_details(r["model_summary"]) if r.get("model_summary") else "")
        level = od.get("level")
        if od.get("local_range"):
            low, high = od["local_range"]
            level = f"local {low:.2f}–{high:.2f}"
        elif level is None:
            level = "unavailable"
        self.caption.setText(
            f"{r['layer']}  {r['bits']}-bit   ·   {r['roi']}   ·   {n['active']} OD   ·   "
            f"{n['transistors']} transistor candidates   ·   {n['wells']} wells\n"
            f"OD {r['active_method']}  ·  {od['polarity']} at {level}  ·  "
            f"Poly {poly['polarity']} ({poly['method']})   ·   {r['contact_source']}\n"
            f"{len(r.get('finger_groups', []))} groups  ·  {len(r.get('merged_regions', []))} possible merges"
            f"  ·  {sum(counts.values())} rejected  ·  Wells: {r.get('well_method', 'unspecified')}"
            + ("  ·  Local model" if r.get("model_summary") else "")
        )
        messages = list(r["warnings"])
        if r.get("rejections_truncated"):
            messages.insert(0, "Only the first rejected entries are listed. Counts cover all entries.")
        self.warning.setText("  ".join(messages))
        self.warning.setToolTip(self.warning.text())

    def fit(self):
        if self.report:
            self.view.auto_fit = True
            self.view.fitInView(self.view.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def zoom(self):
        c = self.current()
        if c:
            x, y, w, h = c["box"]
            x0, y0 = self.report["roi"][:2]
            margin = self.report["parameters"]["pitch"] * 2
            self.view.auto_fit = False
            self.view.fitInView(
                x - x0 - margin,
                y - y0 - margin,
                w + 2 * margin,
                h + 2 * margin,
                Qt.AspectRatioMode.KeepAspectRatio,
            )

    def draw(self, *_):
        if self.maps is None:
            return
        plane = "field" if self.base.currentIndex() % 2 else "gray"
        visible = (
            [k for k, c in self.toggles.items() if c.isChecked() and k in self.maps]
            if self.base.currentIndex() < 2
            else []
        )
        rgb = detector.overlay(self.maps, visible, plane)
        roi = self.report["roi"]
        old = self.view.transform()
        keep = self.view.roi == roi and not self.view.auto_fit
        center = self.view.mapToScene(self.view.viewport().rect().center())
        self.view.set_source(png_bytes(rgb), roi, roi[2:])
        if keep:
            self.view.setTransform(old)
            self.view.centerOn(center)
            self.view.auto_fit = False
        self.mark()

    def current(self):
        item = self.items.currentItem()
        return (
            self.displayed[item.data(Qt.ItemDataRole.UserRole)]
            if self.report and item
            else None
        )

    def populate(self, *_):
        self.items.clear()
        self.displayed = []
        category = self.filter.currentText()
        source = DIAGNOSTICS.get(category)
        self.reason.setVisible(source == "rejections")
        self.evidence.setVisible(not source)
        self.hint.setText(
            "Read-only image diagnostics. This selection cannot be saved as a transistor."
            if source else
            "Scores describe image evidence only. Banks A and B have no assigned pins. "
            "Review leaves the netlist unchanged."
        )
        if not self.report:
            return
        if source:
            selected = self.reason.currentData() if source == "rejections" else ""
            self.displayed = [
                diagnostic_item(c, source)
                for c in self.report.get(source, [])
                if not selected or c.get("reason") == selected
            ]
        else:
            self.displayed = [
                c for c in self.report["candidates"]
                if category == "All" or c["kind"] == category.lower()
            ]
        self.results.setText(f"{category if source else 'Image candidates'}  ·  {len(self.displayed)}")
        for i, c in enumerate(self.displayed):
            if source == "finger_groups":
                label = f"{len(c['members'])} fingers  ·  {c['axis']}"
            elif source:
                label = c["reason"].replace("_", " ")
            else:
                x, y = c["center"]
                label = f"{c['kind']}  {x:.0f}, {y:.0f}"
                if c.get("confidence") is not None:
                    label += f"  ·  {c['confidence']:.0%}"
                if c.get("review"):
                    label += "  ·  " + c["review"]["status"]
            item = QListWidgetItem(f"{c['id']}  {label}")
            item.setData(Qt.ItemDataRole.UserRole, i)
            item.setToolTip("\n".join([label, f"Box  {c['box']}", *optical_scores(c)]))
            self.items.addItem(item)
        if self.items.count():
            self.items.setCurrentRow(0)
        else:
            self.select()

    def pick(self, x, y):
        choices = []
        for i in range(self.items.count()):
            c = self.displayed[i]
            a, b, w, h = c["box"]
            if (
                a <= x < a + w
                and b <= y < b + h
                and cv2.pointPolygonTest(np.array(c["outline"], np.float32), (x, y), False) >= 0
            ):
                choices.append((c.get("kind") != "transistor", c["area_px"], i))
        if choices:
            self.items.setCurrentRow(min(choices)[2])

    def mark(self):
        self.view.clear_marks()
        c = self.current()
        if not c or self.base.currentIndex() >= 2:
            return
        x, y = self.report["roi"][:2]
        contour = QPolygonF([QPointF(u - x, v - y) for u, v in c["outline"]])
        for color, width in (("#152131", 3), ("#ffffff", 1)):
            pen = QPen(QColor(color), width)
            pen.setCosmetic(True)
            item = self.view.scene().addPolygon(contour, pen)
            item.setData(0, "landmark")
        if self.centerline.isChecked():
            lines = [c.get("centerline", [])]
            if c.get("diagnostic") == "finger_groups":
                members = set(c["members"])
                lines = [d.get("centerline", []) for d in self.report["candidates"] if d["id"] in members]
            for points in lines:
                if len(points) < 2:
                    continue
                path = QPainterPath(QPointF(points[0][0] - x, points[0][1] - y))
                for u, v in points[1:]:
                    path.lineTo(u - x, v - y)
                for color, width in (("#152131", 4), ("#62f3da", 2)):
                    pen = QPen(QColor(color), width)
                    pen.setCosmetic(True)
                    self.view.scene().addPath(path, pen).setData(0, "landmark")
        if c.get("kind") == "transistor" and "diagnostic" not in c:
            for k, label in (("bank_a", "A"), ("bank_b", "B")):
                self.view.mark(c[k]["point"], label, True)
        elif "diagnostic" not in c:
            self.view.mark(c["center"], c["id"])

    def select(self, *_):
        self.mark()
        c = self.current()
        self.save_button.setEnabled(bool(c and "diagnostic" not in c and not self.report["stale"]))
        self.details.clear()
        self.note.clear()
        self.status.setCurrentIndex(0)
        if not c:
            return
        if c.get("diagnostic"):
            lines = [f"{c['id']}  ·  {c.get('axis') or 'region'}", f"Box  {c['box']}"]
            if c["diagnostic"] == "finger_groups":
                lines.append("Members  " + ", ".join(c["members"]))
                lines.append("Parallel image geometry. Common wiring is unverified.")
            else:
                lines.append("Reason  " + c["reason"].replace("_", " "))
                lines.extend(optical_scores(c))
                for name, value in (c.get("metrics") or {}).items():
                    lines.append(f"{name.replace('_', ' ')}  {value}")
                if c["diagnostic"] == "merged_regions":
                    if "parts" in c:
                        lines.append(f"{c['parts']} cores after erosion by {c['erosion_px']} px")
                    lines.append("A shared region can be intentional. The mask remains intact.")
            self.details.setPlainText("\n".join(lines))
            return
        if c.get("review"):
            self.note.setText(c["review"]["note"])
            self.status.setCurrentText(c["review"]["status"])
        lines = [f"{c['id']}   ·   {c['area_px']} px²", f"Box  {c['box']}"]
        lines.extend(optical_scores(c))
        if c.get("possible_merge"):
            lines.append("Narrow bridge detected. Inspect Merged regions.")
        if c.get("inferred"):
            lines.append("Inferred from background. Material is unverified.")
        if c["kind"] == "transistor":
            lines.extend(
                [
                    f"{c['axis']} gate on {c['active_id']}",
                    f"W ≈ {c['gate_width_px']} px   L ≈ {c['gate_length_px']} px",
                    f"Bank support   A {c['bank_a']['support']:.0%}   B {c['bank_b']['support']:.0%}",
                    f"Poly median   {c['gate_median']:.1f} DN at gate",
                    f"OD field   A {c['bank_a']['field_median']:.1f}   B {c['bank_b']['field_median']:.1f} DN",
                    f"Contact hints on {c['contact_sides']} of 2 sides",
                    f"Well overlap   {', '.join(c['well_ids']) or 'none'}",
                ]
            )
        elif c["clipped"]:
            lines.append("Touches image boundary")
        self.details.setPlainText("\n".join(lines))

    def save(self):
        c = self.current()
        if not c or "diagnostic" in c or self.report["stale"]:
            return
        r = self.report
        scan.review(
            self.project,
            r["job_id"],
            r["index"],
            c["id"],
            self.status.currentText(),
            self.note.text(),
            (c["review"] or {}).get("revision"),
            "GUI",
        )
        row = self.items.currentRow()
        self.report, self.maps = scan.read(self.project, r["job_id"], r["index"])
        self.populate()
        self.items.setCurrentRow(row)
        self.window.research.refresh()

    def simulate(self):
        from circuit_store import from_job
        from circuit_ui import open_circuit
        open_circuit(self.window, from_job(self.project, self.report["job_id"], self.report["index"]), self)

    def open_multilayer(self):
        from multilayer_ui import MultilayerDialog
        dialog = MultilayerDialog(self.window, parent=self)
        dialog.new(self.report["job_id"], self.report["index"])
        dialog.exec()
        dialog.deleteLater()

    def open_variants(self):
        from net_ui import VariantDialog
        dialog = VariantDialog(self.window, self.report["job_id"], self.report["index"], self)
        dialog.exec()
        dialog.deleteLater()

    def export(self):
        r = self.report
        if not r:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export current scan region",
            f"Active-{r['job_id'][:8]}-{r['index'] + 1}.json",
            "Report and outlines (*.json);;Mask planes and report (*.npz);;Overlay (*.png)",
        )
        if not path:
            return
        if path.lower().endswith(".png"):
            plane = "field" if self.base.currentIndex() % 2 else "gray"
            visible = [
                k for k, c in self.toggles.items()
                if self.base.currentIndex() < 2 and c.isChecked() and k in self.maps
            ]
            Path(path).write_bytes(png_bytes(detector.overlay(self.maps, visible, plane)))
        elif path.lower().endswith(".npz"):
            np.savez_compressed(path, report=json.dumps(r, allow_nan=False), **self.maps)
        else:
            Path(path).write_text(json.dumps(r, indent=2, allow_nan=False), encoding="utf-8")

    def done(self, result):
        self.timer.stop()
        super().done(result)
