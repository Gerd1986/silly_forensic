"""Stack landmarks, aligned previews, cell footprint editing and match review."""

import math
import sqlite3

import numpy as np
from PySide6.QtCore import Qt, QTimer, QRectF
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSlider,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from image_preview import image_size
from image_regions import layer_path, png_bytes
from logic_analysis import PINS
from pairing_ui import CropPane, SourceView
import cell_library as cells
import stack_model as stack
from stack_tools import state


def button(layout, title, action):
    widget = QPushButton(title)

    def click():
        try:
            action()
        except (ValueError, KeyError, TypeError, OSError, sqlite3.Error) as exc:
            QMessageBox.warning(widget, title, str(exc))

    widget.clicked.connect(click)
    layout.addWidget(widget)
    return widget


def controls(root):
    row = QHBoxLayout()
    root.addLayout(row)
    return row


def page(tabs, name):
    widget = QWidget()
    tabs.addTab(widget, name)
    return QVBoxLayout(widget)


def accept_buttons(dialog, layout):
    buttons = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
    )
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)


def view_image(view, image, mask, roi):
    view.set_source(png_bytes(image, mask), roi, [image.shape[1], image.shape[0]])


def visible(window, layer):
    with window.db() as db:
        w, h = image_size(layer_path(db, window.project, layer))
    if window.current_layer == layer and window.viewer.pix:
        x, y, rw, rh = window.research.visible_roi()
        l, t = max(0, min(w - 1, math.floor(x))), max(0, min(h - 1, math.floor(y)))
        return [l, t, max(1, min(w, math.ceil(x + rw)) - l), max(1, min(h, math.ceil(y + rh)) - t)]
    return [0, 0, w, h]


def fill_list(widget, items, text):
    previous = widget.currentItem()
    key = previous.data(Qt.ItemDataRole.UserRole)["id"] if previous else None
    widget.clear()
    for data in items:
        item = QListWidgetItem(text(data))
        item.setData(Qt.ItemDataRole.UserRole, data)
        widget.addItem(item)
        if data["id"] == key:
            widget.setCurrentItem(item)
    if widget.currentRow() < 0 and widget.count():
        widget.setCurrentRow(0)


def selected(widget):
    if not widget.currentItem():
        raise ValueError("Select an item first")
    return widget.currentItem().data(Qt.ItemDataRole.UserRole)


class TemplateEditor(QDialog):
    def __init__(self, parent, reference, layers, roi, frames, existing=None):
        super().__init__(parent)
        self.setWindowTitle("Cell template")
        self.resize(800, 650)
        self.frames = {name: (gray, mask) for name, gray, mask in frames}
        self.roi = roi
        self.footprint = existing["roi"] if existing else None
        self.pins = dict(existing["pins"]) if existing else {}
        self.excludes = dict(existing["excludes"]) if existing else {}
        self.pending = None
        root = QVBoxLayout(self)
        form = QFormLayout()
        self.name = QLineEdit(existing["name"] if existing else "")
        self.kind = QComboBox()
        self.kind.addItems(["", *PINS])
        self.kind.setCurrentText(existing["kind"] if existing else "")
        self.evidence = QLineEdit(existing["evidence"] if existing else "")
        form.addRow("Template name", self.name)
        form.addRow("Gate type (blank for unknown)", self.kind)
        form.addRow("Function evidence", self.evidence)
        root.addLayout(form)
        row = controls(root)
        self.layer = QComboBox()
        self.layer.addItems(layers)
        row.addWidget(self.layer)
        self.mode = QComboBox()
        self.mode.addItems(
            [
                "Footprint: click opposite corners",
                "Pin: click position",
                "Exclude: click opposite corners",
            ]
        )
        row.addWidget(self.mode)
        button(row, "Clear pins and masks", self.clear)
        self.view = SourceView()
        root.addWidget(self.view, 1)
        self.info = QLabel()
        root.addWidget(self.info)
        self.layer.currentTextChanged.connect(self.redraw)
        self.mode.currentIndexChanged.connect(self.redraw)
        self.view.pointPicked.connect(self.pick)
        self.redraw()
        accept_buttons(self, root)

    def clear(self):
        self.pins = {}
        self.excludes = {}
        self.redraw()

    def rect(self, rect, color):
        x, y, w, h = rect
        l, t, rw, rh = self.roi
        ow, oh = self.view.output_size
        pen = QPen(QColor(color), 2)
        pen.setCosmetic(True)
        self.view.scene().addRect(
            (x - l) * ow / rw, (y - t) * oh / rh, w * ow / rw, h * oh / rh, pen
        )

    def redraw(self, *_):
        self.pending = None
        name = self.layer.currentText()
        image, mask = self.frames[name]
        view_image(self.view, image, mask, self.roi)
        if self.footprint:
            l, t, w, h = self.footprint
            self.rect(self.footprint, "#ffbe40")
            for x, y, rw, rh in self.excludes.get(name, []):
                self.rect([l + x, t + y, rw, rh], "#ff5485")
            for label, pin in self.pins.items():
                if pin["layer"] == name:
                    x, y = pin["xy"]
                    self.view.mark([l + x, t + y], label, True)
        self.info.setText(f"Footprint {self.footprint or 'unset'}    Pins: {', '.join(self.pins)}")

    def pick(self, x, y):
        mode = self.mode.currentIndex()
        layer = self.layer.currentText()
        if mode and not self.footprint:
            self.info.setText("Draw the footprint first.")
            return
        if mode == 1:
            l, t, w, h = self.footprint
            if l <= x <= l + w and t <= y <= t + h:
                name, ok = QInputDialog.getText(self, "Pin", "Pin name")
                if ok and name.strip():
                    self.pins[name.strip()] = {"layer": layer, "xy": [x - l, y - t]}
                    self.redraw()
            return
        if self.pending is None:
            self.pending = [x, y]
            self.view.mark([x, y], "1")
            return
        a, b = self.pending
        l, t = math.floor(min(a, x)), math.floor(min(b, y))
        r, d = math.ceil(max(a, x)), math.ceil(max(b, y))
        if mode == 0:
            self.footprint = [l, t, r - l, d - t]
            self.clear()
        else:
            fx, fy, fw, fh = self.footprint
            if fx <= l < r <= fx + fw and fy <= t < d <= fy + fh:
                self.excludes.setdefault(layer, []).append([l - fx, t - fy, r - l, d - t])
            self.redraw()


class StackDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.project = window.project
        self.setWindowTitle("Layer stack and cell library")
        self.resize(900, 710)
        self.active_job = None
        self.offset = 0
        self.timer = QTimer(self)
        self.timer.setInterval(10)
        self.timer.timeout.connect(self.step)
        with window.db() as db:
            self.data = state(db)
        root = QVBoxLayout(self)
        row = controls(root)
        row.addWidget(QLabel("Reference"))
        self.base = QComboBox()
        self.base.addItems(self.data["layers"])
        self.base.setCurrentText(self.data["settings"]["reference"] or window.current_layer)
        row.addWidget(self.base)
        button(row, "Stack settings", self.configure)
        button(row, "Refresh from project", self.refresh)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs)
        stack_page = page(self.tabs, "Stack")
        row = controls(stack_page)
        self.layer_boxes = {}
        for name in self.data["layers"]:
            box = QCheckBox(name)
            box.setChecked(True)
            self.layer_boxes[name] = box
            row.addWidget(box)
        button(row, "Preview selected layers", self.preview)
        self.anchors = QListWidget()
        stack_page.addWidget(self.anchors)
        row = controls(stack_page)
        button(row, "Add anchor", lambda: self.anchor())
        button(row, "Go to / edit both endpoints", lambda: self.anchor(selected(self.anchors)))
        library = page(self.tabs, "Cell library")
        self.templates = QListWidget()
        library.addWidget(self.templates)
        row = controls(library)
        button(row, "Draw cell and pins", lambda: self.template())
        button(row, "Inspect / edit template", lambda: self.template(selected(self.templates)))
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0.01, 1)
        self.threshold.setValue(0.8)
        row.addWidget(QLabel("Threshold"))
        row.addWidget(self.threshold)
        button(row, "Search visible area", lambda: self.search(False))
        button(row, "Search whole layer", lambda: self.search(True))
        results = page(self.tabs, "Search and review")
        self.jobs = QListWidget()
        self.jobs.setMaximumHeight(125)
        results.addWidget(self.jobs)
        row = controls(results)
        button(row, "Run / resume", self.run)
        button(row, "Pause", self.pause)
        button(row, "Previous hits", lambda: self.paginate(-50))
        button(row, "Next hits", lambda: self.paginate(50))
        self.matches = QListWidget()
        results.addWidget(self.matches)
        button(controls(results), "Compare layers / review pins", self.compare)
        button(controls(results), "Show footprint and pins in main viewer", self.go_to_instance)
        self.info = QLabel()
        root.addWidget(self.info)
        self.jobs.itemSelectionChanged.connect(self.changed_job)
        self.refresh()

    def changed_job(self):
        self.offset = 0
        self.show_hits()

    def layers(self):
        return list(
            dict.fromkeys(
                [
                    self.base.currentText(),
                    *[l for l, b in self.layer_boxes.items() if b.isChecked()],
                ]
            )
        )

    def refresh(self):
        with self.window.db() as db:
            self.data = state(db)
        fill_list(
            self.anchors,
            self.data["anchors"],
            lambda a: f"{' ↔ '.join(a['ends'])}   {a['role']}   {a['label']}   {a['id'][:8]}",
        )
        fill_list(
            self.templates,
            self.data["templates"],
            lambda t: (
                f"{t['name']}   {t['kind'] or 'unknown function'}   {t['roi']}   r{t['revision']}"
            ),
        )
        self.jobs.blockSignals(True)
        fill_list(
            self.jobs,
            self.data["searches"],
            lambda j: f"{j['id'][:8]}   {j['status']}   {j['next_tile']}/{j['total']} tiles",
        )
        self.jobs.blockSignals(False)
        self.show_hits()

    def configure(self):
        cfg = self.data["settings"]
        model, ok = QInputDialog.getItem(
            self,
            "Stack settings",
            "Fit model",
            ["similarity", "affine"],
            int(cfg["model"] == "affine"),
            False,
        )
        if not ok:
            return
        text, ok = QInputDialog.getText(
            self,
            "Reference calibration",
            "µm per pixel, X and Y (blank uses SEM metadata)",
            text=", ".join(map(str, cfg["pixel_size_um"] or []))
            if cfg["reference"] == self.base.currentText()
            else "",
        )
        if ok:
            scale = [float(x) for x in text.split(",")] if text.strip() else None
            with self.window.db() as db:
                stack.configure(
                    db, self.project, self.base.currentText(), scale, model, cfg["revision"]
                )
            self.refresh()

    def preview(self):
        base = self.base.currentText()
        roi = visible(self.window, base)
        with self.window.db() as db:
            meta, frames = stack.preview(db, self.project, base, self.layers(), roi)
        dialog = QDialog(self)
        dialog.setWindowTitle("Registered layers in " + base + " pixels")
        dialog.resize(850, 650)
        layout = QVBoxLayout(dialog)
        view = SourceView()
        layout.addWidget(view, 1)
        sliders = []

        def draw(*_):
            mixed = np.zeros_like(frames[0][1], dtype=float)
            occupied = np.zeros_like(frames[0][2], dtype=bool)
            for (_, gray, mask), slider in zip(frames, sliders):
                alpha = slider.value() / 100
                if alpha:
                    common = mask & occupied
                    mixed[common] = mixed[common] * (1 - alpha) + gray[common] * alpha
                    mixed[mask & ~occupied] = gray[mask & ~occupied]
                    occupied |= mask
            view_image(view, mixed.astype(np.uint8), occupied, roi)

        for i, (name, _, _) in enumerate(frames):
            row = controls(layout)
            info = meta["layers"][name]
            checks = info["checks"]
            route = " → ".join([name, *[e["target"] for e in info["route"]]])
            nearest = (
                f"{checks[0]['error_um']:.3g} µm"
                if checks and checks[0]["error_um"] is not None
                else f"{checks[0]['error_px']:.3g} px"
                if checks
                else "none"
            )
            row.addWidget(QLabel(f"{route}   nearest check: {nearest}"))
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(100 if i == 0 else 35)
            row.addWidget(slider)
            sliders.append(slider)
            slider.valueChanged.connect(draw)
        draw()
        dialog.exec()

    def anchor(self, existing=None):
        if existing:
            names = list(existing["ends"])
        else:
            base = self.base.currentText()
            other, ok = QInputDialog.getItem(
                self,
                "Stack anchor",
                "Second layer",
                [n for n in self.data["layers"] if n != base],
                0,
                False,
            )
            if not ok or not other:
                return
            names = [base, other]
        dialog = QDialog(self)
        dialog.resize(920, 550)
        dialog.setWindowTitle("Pick the same landmark on both source layers")
        layout = QVBoxLayout(dialog)
        split = QSplitter()
        layout.addWidget(split)
        points = {}
        for name in names:
            with self.window.db() as db:
                path = layer_path(db, self.project, name)
            roi = visible(self.window, name)
            if existing:
                p = stack.locate(path, existing["ends"][name])
                points[name] = p
                roi = [p[0] - 64, p[1] - 64, 128, 128]
            pane = CropPane(name, path, roi)
            split.addWidget(pane)

            def mark(x, y, n=name, pane=pane):
                points[n] = [x, y]
                pane.view.clear_marks()
                pane.view.mark([x, y], n, True)

            pane.view.pointPicked.connect(mark)
            if name in points:
                mark(*points[name])
        form = QFormLayout()
        layout.addLayout(form)
        role = QComboBox()
        role.addItems(["fit", "check", "disabled"])
        role.setCurrentText(existing["role"] if existing else "fit")
        namebox = QLineEdit(existing["label"] if existing else "")
        form.addRow("Role", role)
        form.addRow("Label", namebox)
        accept_buttons(dialog, layout)
        if dialog.exec():
            if len(points) != 2:
                raise ValueError("Select both endpoints")
            a, b = names
            with self.window.db() as db:
                stack.save_anchor(
                    db,
                    self.project,
                    a,
                    points[a],
                    b,
                    points[b],
                    role.currentText(),
                    namebox.text(),
                    existing["id"] if existing else None,
                    existing["revision"] if existing else None,
                )
            self.refresh()

    def template(self, existing=None):
        base = existing["reference"] if existing else self.base.currentText()
        layers = existing["layers"] if existing else self.layers()
        roi = existing["roi"] if existing else visible(self.window, base)
        with self.window.db() as db:
            meta, frames = stack.preview(db, self.project, base, layers, roi, stretch=True)
        editor = TemplateEditor(self, base, layers, roi, frames, existing)
        if editor.exec():
            if not editor.footprint:
                raise ValueError("Draw the cell footprint first")
            with self.window.db() as db:
                cells.save_template(
                    db,
                    self.project,
                    editor.name.text(),
                    base,
                    layers,
                    editor.footprint,
                    editor.pins,
                    editor.excludes,
                    editor.kind.currentText(),
                    editor.evidence.text(),
                    existing["id"] if existing else None,
                    existing["revision"] if existing else None,
                    meta["stack_revision"],
                )
            self.refresh()

    def search(self, whole):
        template = selected(self.templates)
        if not whole and self.window.current_layer != template["reference"]:
            raise ValueError(
                "Select the template reference layer in the main viewer for a visible-area search"
            )
        roi = None if whole else visible(self.window, template["reference"])
        with self.window.db() as db:
            job = cells.start_search(db, self.project, template["id"], roi, self.threshold.value())
        self.refresh()
        for i in range(self.jobs.count()):
            if self.jobs.item(i).data(Qt.ItemDataRole.UserRole)["id"] == job["id"]:
                self.jobs.setCurrentRow(i)
        self.tabs.setCurrentIndex(2)
        self.run()

    def run(self):
        job = selected(self.jobs)
        if self.active_job and self.active_job["id"] != job["id"]:
            self.pause()
        if self.active_job:
            return
        if job["status"] == "complete":
            return
        if job["status"] == "paused":
            with self.window.db() as db:
                job = cells.advance(db, self.project, job["id"], job["revision"], "resume")
        self.active_job = job
        self.timer.start()

    def pause(self):
        job = self.active_job or selected(self.jobs)
        self.timer.stop()
        self.active_job = None
        if job["status"] == "running":
            with self.window.db() as db:
                cells.advance(db, self.project, job["id"], job["revision"], "pause")
        self.refresh()

    def step(self):
        job = self.active_job
        try:
            with self.window.db() as db:
                self.active_job = cells.advance(db, self.project, job["id"], job["revision"])
            job = self.active_job
            if job["status"] == "complete":
                self.active_job = None
                self.timer.stop()
            self.info.setText(f"{job['next_tile']}/{job['total']} tiles saved")
            if job["status"] == "complete" or job["next_tile"] % 8 == 0:
                self.refresh()
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.timer.stop()
            self.active_job = None
            self.info.setText(str(exc))
            self.refresh()

    def paginate(self, n):
        self.offset = max(0, self.offset + n)
        self.show_hits()

    def show_hits(self):
        if not self.jobs.currentItem():
            self.matches.clear()
            return
        with self.window.db() as db:
            hits = cells.hits(db, selected(self.jobs)["id"], 50, self.offset)
        fill_list(
            self.matches,
            hits,
            lambda h: (
                f"{h['score']:.3f}   {h['orientation']}   {h['roi'][:2]}   {h['status']}   {h['id'][:8]}"
            ),
        )

    def compare(self):
        item = selected(self.matches)
        with self.window.db() as db:
            hit, frames = cells.compare(db, self.project, item["id"])
        dialog = QDialog(self)
        dialog.resize(800, 550)
        dialog.setWindowTitle("Review cell instance")
        root = QVBoxLayout(dialog)
        tabs = QTabWidget()
        root.addWidget(tabs)
        for i in range(0, len(frames), 2):
            layer = frames[i][0].removesuffix(" template")
            panel = page(tabs, f"{layer}   {hit['layer_scores'][layer]:.3f}")
            row = controls(panel)
            for label, gray, mask in frames[i : i + 2]:
                col = QVBoxLayout()
                row.addLayout(col)
                col.addWidget(QLabel(label))
                view = SourceView()
                col.addWidget(view)
                view_image(view, gray, mask, hit["roi"])
                for name, pin in hit["pins"].items():
                    if pin["layer"] == layer:
                        view.mark(pin["reference_xy"], name, True)
        form = QFormLayout()
        root.addLayout(form)
        status = QComboBox()
        status.addItems(["candidate", "confirmed", "rejected"])
        status.setCurrentText(hit["status"])
        note = QLineEdit(hit["note"])
        traces = QLineEdit()
        traces.setPlaceholderText("A=12,Y=15")
        form.addRow("Status", status)
        form.addRow("Review note", note)
        if hit["kind"] and not hit["logic_cell"]:
            form.addRow("Accepted trace IDs (optional)", traces)
        accept_buttons(dialog, root)
        if dialog.exec():
            mapping = {}
            for part in traces.text().split(",") if traces.text().strip() else []:
                pin, tid = part.split("=")
                mapping[pin.strip()] = int(tid)
            with self.window.db() as db:
                cells.review(
                    db,
                    self.project,
                    hit["id"],
                    hit["revision"],
                    status.currentText(),
                    note.text(),
                    mapping,
                )
            self.refresh()

    def go_to_instance(self):
        key = selected(self.matches)["id"]
        with self.window.db() as db:
            hit, template, _, _ = cells.current_instance(db, self.project, key)
        layer = hit["reference"]
        matches = self.window.layers.findItems(layer, Qt.MatchFlag.MatchExactly)
        self.window.layers.setCurrentItem(matches[0])
        viewer = self.window.viewer
        for item in list(viewer.scene_.items()):
            if item.data(0) == "cell_overlay":
                viewer.scene_.removeItem(item)
        rect = QRectF(*hit["roi"])
        color = QColor(
            {"confirmed": "#55e08e", "rejected": "#ff7777", "candidate": "#ffc857"}[hit["status"]]
        )
        pen = QPen(color, 2)
        pen.setCosmetic(True)
        box = viewer.scene_.addRect(rect, pen)
        box.setData(0, "cell_overlay")
        box.setZValue(9)

        def label(x, y, text):
            item = viewer.scene_.addSimpleText(text)
            item.setData(0, "cell_overlay")
            item.setBrush(color)
            item.setPos(x, y)
            item.setZValue(10)
            item.setFlag(item.GraphicsItemFlag.ItemIgnoresTransformations)

        label(
            rect.left(), rect.bottom(), f"{template['name']}  {hit['orientation']}  {hit['status']}"
        )
        for name, pin in hit["pins"].items():
            x, y = pin["reference_xy"]
            dot = viewer.scene_.addEllipse(x - 1, y - 1, 2, 2, pen)
            dot.setData(0, "cell_overlay")
            dot.setZValue(10)
            label(x + 1, y, name)
        viewer.fitInView(rect.adjusted(-12, -12, 12, 12), Qt.AspectRatioMode.KeepAspectRatio)
        self.accept()

    def done(self, result):
        self.timer.stop()
        if self.active_job:
            job = self.active_job
            with self.window.db() as db:
                stack.lock(db)
                latest = stack.get(db, "cell_searches", job["id"])
                if latest["status"] == "running" and latest["revision"] == job["revision"]:
                    cells.advance(db, self.project, job["id"], job["revision"], "pause")
            self.active_job = None
        super().done(result)
