"""Desktop setup and live review of the project-local assistant."""

from datetime import datetime
import os
from pathlib import Path
import sqlite3

from PySide6.QtCore import Qt, QThread, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QSpinBox,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
)

import analysis_jobs as jobs
import assistant_plan
from assistant_report import fmt, table
import project_assistant as assistant
from project_session import ProjectSession
from stack_ui import button, controls, page


def message(text):
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


def number(value, maximum, minimum=1):
    spin = QSpinBox()
    spin.setRange(minimum, maximum)
    spin.setValue(value)
    return spin


def directory(form, title, default):
    widget = QLineEdit(str(default))

    def choose():
        value = QFileDialog.getExistingDirectory(widget, title, widget.text())
        if value:
            widget.setText(value)

    row = QHBoxLayout()
    row.addWidget(widget)
    button(row, "Browse…", choose)
    form.addRow(title, row)
    return widget


def summary(plan, r):
    rows = []
    for src in plan["layers"]:
        item = r.get("layers", {}).get(src["layer"], {})
        q = item.get("quality")
        size = " × ".join(map(str, q["size"])) if q else "—"
        status = "Ready" if q else ("Imported" if item else "Planned")
        if (q and q["warnings"]) or item.get("review_required_edges"):
            status = "Review"
        rows.append(
            [
                src["layer"],
                Path(src["folder"]).name,
                src["source_count"],
                src["method"],
                src["bits"],
                size,
                status,
            ]
        )
    out = [table(["Layer", "Source", "Images", "Method", "Bits", "Size", "State"], rows)]
    out.append(f"<p>Source · {fmt(plan['folder'])}</p>")
    if plan["ignored_folders"]:
        out.append(f"<p>Skipped · {fmt(', '.join(plan['ignored_folders']))}</p>")
    s = r.get("selected_stack", r.get("stack"))
    if s:
        out.append(
            f"<p><b>Stack</b> · {'Passed' if s['ready'] else 'Review needed'} · {s['check_points']} check points · RMS {fmt(s['after']['rms'])} px</p>"
        )
        out.extend(f"<p>{fmt(issue)}</p>" for issue in s["issues"][:4])
    if r.get("scan"):
        scan = r["scan"]
        out.append(
            f"<p><b>Poly</b> · {len(scan['rois'])} regions · {fmt(scan['coverage_pct'])}% of source pixels</p>"
        )
    if r.get("active"):
        a = r["active"]
        out.append(
            f"<p><b>Candidates</b> · {a['active']} Active · {a['transistors']} transistors · {a['wells']} possible wells</p>"
        )
    if r.get("nets"):
        out.append(
            table(
                ["Region", "Draft nets", "Cross-layer", "Open pins"],
                [
                    [n["index"] + 1, n["nets"], n["multilayer"], n["unassigned_pins"]]
                    for n in r["nets"]
                ],
            )
        )
        out.append(
            "<p>Verify proposed contacts and transistor terminals against the original layers.</p>"
        )
    out.extend(f"<p>⚠ &nbsp;{fmt(w)}</p>" for w in r.get("warnings", []))
    return "".join(out).replace("<table>", '<table width="98%" cellpadding="5" cellspacing="0">')


class Setup(QThread):
    """Tile header inspection may take time on network drives. Keep Qt responsive."""

    def __init__(self, parent, session, run_name, options):
        super().__init__(parent)
        self.session = session
        self.run_name = run_name
        self.options = options
        self.error = None

    def run(self):
        try:
            if self.run_name is None:
                self.result = assistant_plan.plan(self.session, **self.options)
            else:
                self.result = assistant.start(self.session, self.run_name, **self.options)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class AssistantDialog(QDialog):
    def __init__(self, window, key=""):
        super().__init__(window)
        self.window = window
        self.project = window.project
        self.thread = None
        self.data = None
        self.setWindowTitle("Project assistant")
        self.resize(820, 654)
        root = QVBoxLayout(self)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs)
        new = page(self.tabs, "New project")
        new.addWidget(
            message(
                "Create a fresh project from a folder containing Poly and consecutive metals. The assistant links single images, stitches image sets and checks the alignment. Originals stay in place."
            )
        )
        self.session = ProjectSession(desktop=True)
        # The desktop has its own selection. Leave the MCP restart pointer untouched.
        form = QFormLayout()
        new.addLayout(form)
        self.name = QLineEdit("SiFo_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
        form.addRow("New project name", self.name)
        self.source = directory(form, "Image root", self.session.source_roots[0])
        self.dest = directory(form, "Save under", self.session.default_root)
        self.folders = QLineEdit()
        self.folders.setPlaceholderText(
            "Auto-detect, or list exact subfolders in order, e.g. poly, m1, m2, m3"
        )
        form.addRow("Layer folders", self.folders)
        options = QHBoxLayout()
        self.pitch = number(22, 128, 4)
        self.limit = number(3, 16)
        self.overlap = QLineEdit()
        self.overlap.setPlaceholderText("Auto or X,Y in %")
        for text, field in (
            ("Pitch (px)", self.pitch),
            ("Max. regions", self.limit),
            ("Grid overlap", self.overlap),
        ):
            options.addWidget(QLabel(text))
            options.addWidget(field)
        form.addRow("Analysis", options)
        self.roi = QLineEdit()
        self.roi.setPlaceholderText(
            "Automatic samples up to 512 × 512 px, or enter x, y, width, height"
        )
        form.addRow("Poly area", self.roi)
        self.activate = QCheckBox(
            "Automatically activate the first stack if it passes independent checks"
        )
        self.activate.setChecked(True)
        form.addRow(self.activate)
        self.preview = QTextBrowser()
        self.preview.setPlainText(
            "Check folders to preview the layer order, or start directly.\n\nActive and transistor detection covers the selected regions. A failed stack pauses the run before drafting nets. No contacts or devices are accepted automatically."
        )
        new.addWidget(self.preview, 1)
        row = controls(new)
        self.check_button = button(row, "Check folders", lambda: self.setup(False))
        row.addStretch()
        self.start_button = button(row, "Create and run", lambda: self.setup(True))
        self.start_button.setStyleSheet(
            "QPushButton:enabled{background:#09695e;color:white;font-weight:600;border-radius:4px;padding:8px 18px}"
        )
        monitor = page(self.tabs, "Progress and results")
        self.location = message("")
        self.location.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        monitor.addWidget(self.location)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        monitor.addWidget(self.progress)
        self.status = message("")
        monitor.addWidget(self.status)
        self.results = QTextBrowser()
        monitor.addWidget(self.results, 1)
        row = controls(monitor)
        self.stack = button(row, "Precision stack…", self.open_stack)
        self.active = button(
            row,
            "Active scan…",
            lambda: window.open_active_scanner(self.data["report"]["active"]["job_id"]),
        )
        self.regions = QComboBox()
        row.addWidget(self.regions, 1)
        self.nets = button(
            row, "Net draft…", lambda: window.open_multilayer(self.regions.currentData())
        )
        self.html = button(row, "HTML report", self.open_report)
        row = controls(monitor)
        self.actions = {
            a: button(row, a.capitalize(), lambda name=a: self.control(name))
            for a in ("pause", "resume", "cancel")
        }
        row.addStretch()
        self.note = message(
            "You can close this dialog while analysis runs. Reopen Project → Project assistant… to see progress."
        )
        root.addWidget(self.note)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.key = key
        if key:
            self.tabs.setTabEnabled(0, False)
        elif self.project:
            jobs_here = jobs.recent(self.project, 1, kind="assistant")
            if jobs_here:
                self.key = jobs_here[0]["job_id"]
        self.tabs.setTabEnabled(1, bool(self.key))
        if self.key:
            self.monitor()

    def setup(self, run):
        def values(widget, cast):
            text = widget.text().strip()
            return [cast(s.strip()) for s in text.split(",")] if text else None

        name = self.name.text().strip()
        if run and not name:
            raise ValueError("Provide a new project name")
        roi = values(self.roi, int)
        options = dict(
            folder=self.source.text().strip(),
            pitch=self.pitch.value(),
            folders=values(self.folders, str),
            max_regions=self.limit.value(),
            auto_activate=self.activate.isChecked(),
            rois=[roi] if roi is not None else None,
            overlap_percent=values(self.overlap, float),
        )
        if run:
            options["parent"] = self.dest.text().strip()
        session = ProjectSession(desktop=True)
        # A local user may choose a different directory explicitly. Never expand configured roots.
        if not os.environ.get("SILICONRE_SOURCE_ROOTS") and Path(options["folder"]).is_absolute():
            session.source_roots = (Path(options["folder"]).resolve(),)
        if (
            run
            and not os.environ.get("SILICONRE_PROJECT_ROOTS")
            and Path(options["parent"]).is_absolute()
        ):
            session.project_roots = (Path(options["parent"]).resolve(),)
        self.preview.setPlainText("Checking image folders and tile headers…")
        self.tabs.setEnabled(False)
        self.thread = Setup(self, session, name if run else None, options)
        self.thread.finished.connect(self.setup_done)
        self.thread.start()

    def setup_done(self):
        thread, self.thread = self.thread, None
        thread.deleteLater()
        self.tabs.setEnabled(True)
        if thread.error:
            self.preview.setPlainText(thread.error)
        elif thread.run_name is None:
            self.preview.setHtml(summary(thread.result, {}))
        else:
            self.preview.setHtml(summary(thread.result["plan"], {}))
            self.project = Path(thread.result["project"])
            self.key = thread.result["job_id"]
            self.window.show_assistant_project(self.project)
            self.name.setText(thread.run_name + "_next")
            self.monitor()

    def monitor(self):
        self.tabs.setTabEnabled(1, True)
        self.tabs.setCurrentIndex(1)
        self.timer.start(850)
        self.refresh()

    def refresh(self):
        try:
            d = assistant.read(self.project, self.key)
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.status.setText(str(exc))
            return
        if d == self.data:
            return
        self.data = d
        r = d["report"]
        self.location.setText(f"{self.project}   ·   {self.key[:8]}")
        self.progress.setValue(round(d["percent"] * 10))
        self.progress.setFormat(f"{d['percent']:.1f}%   ·   {d['status']}")
        msg = d["message"]
        if d["current_job"]:
            child = d["current_job"]
            msg += f"   ·   {child['message']} ({child['done']}/{child['total']})"
        self.status.setText(msg + ("  ·  " + d["error"] if d["error"] else ""))
        pos = self.results.verticalScrollBar().value()
        self.results.setHtml(summary(d["plan"], r))
        self.results.verticalScrollBar().setValue(pos)
        self.stack.setEnabled("stack" in r)
        self.active.setEnabled("active" in r)
        index = self.regions.currentIndex()
        self.regions.clear()
        for n in r["nets"]:
            self.regions.addItem(f"Region {n['index'] + 1} · {n['roi']}", n["job_id"])
        self.regions.setCurrentIndex(max(0, index))
        self.nets.setEnabled(bool(r["nets"]))
        self.html.setEnabled(Path(d["files"]["html"]).is_file())
        self.actions["pause"].setEnabled(d["status"] in ("running", "queued"))
        self.actions["resume"].setEnabled(d["status"] in ("paused", "failed"))
        self.actions["cancel"].setEnabled(d["status"] not in ("completed", "cancelled"))
        if d["status"] in ("completed", "cancelled"):
            self.timer.stop()

    def open_stack(self):
        r = self.data["report"]
        self.window.open_precision((r.get("selected_stack") or r["stack"])["job_id"])

    def open_report(self):
        path = Path(self.data["files"]["html"])
        if not path.is_file() or path.resolve() != self.project.resolve() / "reports" / path.name:
            raise ValueError("Report is not available in the local project")
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            raise OSError("Cannot open " + str(path))

    def control(self, action):
        if (
            action == "cancel"
            and QMessageBox.question(
                self,
                "Cancel run",
                "Stop the run permanently? Completed layers and results will be kept.",
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        if action == "resume" and not os.environ.get("SILICONRE_SOURCE_ROOTS"):
            source = Path(self.data["plan"]["folder"])
            if self.project not in jobs.desktop_sources and not any(
                source.is_relative_to(r) for r in self.session.source_roots
            ):
                selected = QFileDialog.getExistingDirectory(
                    self, "Select the original image root to resume", str(source)
                )
                if not selected or Path(selected).resolve() != source:
                    return
                jobs.desktop_sources[self.project] = source
        jobs.control(self.project, self.key, action)
        self.refresh()

    def done(self, result):
        if self.thread is None:
            self.timer.stop()
            super().done(result)
