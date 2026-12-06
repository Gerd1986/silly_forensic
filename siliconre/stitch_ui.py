"""Native review of held-out SEM seam patches and non-destructive mosaic versions."""

import sqlite3
from contextlib import closing

from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QSpinBox,
    QVBoxLayout,
)
from image_regions import png_bytes
from stack_ui import button, controls, fill_list, selected
import stitch_runs as runs


class StitchWorker(QThread):
    progress = Signal(str)
    error = Signal(str)

    def __init__(self, parent, job, action, new_name=""):
        super().__init__(parent)
        self.project = parent.window.project
        self.job, self.action, self.new_name = job, action, new_name

    def run(self):
        try:
            job = self.job
            with closing(sqlite3.connect(self.project / "project.sqlite3", timeout=30)) as db:
                if self.action == "measure":
                    while job["status"] == "measuring" and not self.isInterruptionRequested():
                        with db:
                            job = runs.advance(db, self.project, job["id"], job["revision"])
                        self.progress.emit(f"{job['processed']}/{job['total']} seams measured")
                elif self.action == "solve":
                    with db:
                        solved = runs.finalize(db, self.project, job["id"], job["revision"])
                    counts = solved["counts"]
                    self.progress.emit(
                        f"{counts.get('improved', 0)} improved, "
                        f"{counts.get('baseline_supported', 0)} supported at baseline, "
                        f"{counts.get('review', 0)} open"
                    )
                elif self.action == "publish":

                    def update(done, total, message):
                        self.progress.emit(message)
                        if self.isInterruptionRequested():
                            raise InterruptedError("Writing stopped")

                    with db:
                        runs.publish(
                            db, self.project, job["id"], job["revision"], self.new_name, update
                        )
                    self.progress.emit("Saved new layer: " + self.new_name)
        except Exception as exc:
            self.error.emit(str(exc))


class StitchDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.worker = None
        self.setWindowTitle("Tile seams and mosaic versions")
        self.resize(800, 610)
        root = QVBoxLayout(self)
        row = controls(root)
        self.layer = QComboBox()
        self.layer.addItems([window.layers.item(i).text() for i in range(window.layers.count())])
        self.layer.setCurrentText(window.current_layer)
        row.addWidget(self.layer)
        button(row, "Start flagged seams", self.start)
        button(row, "Start one seam", self.single)
        self.jobs = QListWidget()
        self.jobs.setMaximumHeight(120)
        root.addWidget(self.jobs)
        row = controls(root)
        button(row, "Measure / resume", lambda: self.launch("measure"))
        button(row, "Pause", self.pause)
        button(row, "Solve and validate", lambda: self.launch("solve"))
        button(row, "Save new layer", lambda: self.launch("publish"))
        self.jobs.itemSelectionChanged.connect(self.show_seams)
        self.seams = QListWidget()
        root.addWidget(self.seams)
        row = controls(root)
        row.addWidget(QLabel("Held-out window"))
        self.check = QSpinBox()
        self.check.setRange(1, 3)
        row.addWidget(self.check)
        button(row, "Compare before / after", self.compare)
        button(row, "Refresh", self.refresh)
        self.status = QLabel()
        root.addWidget(self.status)
        self.refresh()

    def refresh(self):
        with self.window.db() as db:
            jobs = runs.list_runs(db)
        fill_list(
            self.jobs,
            jobs,
            lambda j: (
                f"{j['layer']}   {j['status']}   {j['processed']}/{j['total']}   {j['id'][:8]}"
            ),
        )
        self.show_seams()

    def show_seams(self):
        self.seams.clear()
        if not self.jobs.currentItem():
            return
        j = selected(self.jobs)
        with self.window.db() as db:
            for offset in range(0, j["total"], 200):
                for m in runs.inspect_run(db, j["id"], offset, 200)["seams"]:
                    item = QListWidgetItem(
                        f"{m['index']}   {m.get('decision', m.get('status', 'pending'))}   {m.get('reason', '')}"
                    )
                    item.setData(Qt.ItemDataRole.UserRole, m["index"])
                    self.seams.addItem(item)
        if self.seams.count():
            self.seams.setCurrentRow(0)

    def start(self, indices=None):
        with self.window.db() as db:
            job = runs.start(db, self.window.project, self.layer.currentText(), indices)
        self.refresh()
        for i in range(self.jobs.count()):
            if self.jobs.item(i).data(Qt.ItemDataRole.UserRole)["id"] == job["id"]:
                self.jobs.setCurrentRow(i)
                break

    def single(self):
        idx, ok = QInputDialog.getInt(
            self, "Measure a seam", "Manifest edge index (zero based)", 0, 0, 10_000_000
        )
        if ok:
            self.start([idx])

    def launch(self, action):
        if self.worker:
            raise ValueError("A stitch operation is already running")
        j = selected(self.jobs)
        required = {"measure": "measuring", "solve": "measured", "publish": "ready"}[action]
        if j["status"] != required:
            raise ValueError(f"This operation requires status {required}")
        name = ""
        if action == "publish":
            name, ok = QInputDialog.getText(
                self, "Separate mosaic version", "New layer name", text=j["layer"] + "_refined"
            )
            if not ok:
                return
        self.status.setText(
            {
                "solve": "Checking global placements…",
                "publish": "Writing separate BigTIFF…",
                "measure": "Measuring…",
            }[action]
        )
        self.worker = StitchWorker(self, j, action, name)
        self.worker.progress.connect(self.status.setText)
        self.worker.error.connect(self.status.setText)
        self.worker.finished.connect(self.finished_job)
        self.worker.start()

    def finished_job(self):
        worker = self.worker
        self.worker = None
        worker.deleteLater()
        self.refresh()
        if worker.action == "publish":
            self.window.refresh_layers()

    def pause(self):
        if self.worker:
            self.worker.requestInterruption()

    def compare(self):
        if not self.seams.currentItem():
            raise ValueError("Select a measured seam")
        j = selected(self.jobs)
        i = self.seams.currentItem().data(Qt.ItemDataRole.UserRole)
        with self.window.db() as db:
            meta, frames = runs.compare(db, self.window.project, j["id"], i, self.check.value() - 1)
        dialog = QDialog(self)
        dialog.setWindowTitle("Seam " + str(i))
        layout = QVBoxLayout(dialog)
        row = controls(layout)
        for label, image, _ in frames:
            col = QVBoxLayout()
            row.addLayout(col)
            col.addWidget(QLabel(label))
            pix = QPixmap()
            pix.loadFromData(png_bytes(image), "PNG")
            view = QLabel()
            view.setPixmap(pix.scaledToWidth(300, Qt.TransformationMode.FastTransformation))
            col.addWidget(view)
        layout.addWidget(
            QLabel("First tile in red, second tile in cyan. Coincident structures appear gray.")
        )
        layout.addWidget(QLabel(meta["measurement"]["reason"]))
        dialog.exec()

    def done(self, result):
        if self.worker:
            self.worker.requestInterruption()
            self.status.setText("Waiting for the current operation to finish")
            return
        super().done(result)
