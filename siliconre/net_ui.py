"""Desktop review of competing connectivity models and persistent net IDs."""

import json
from pathlib import Path
import sqlite3

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QPushButton,
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
import analysis_jobs as jobs
import net_history
import net_models as logic
import net_variants as variants
from active_ui import combo, number
from image_regions import png_bytes
from pairing_ui import SourceView
from stack_ui import button, controls


def table(headings):
    grid = QTableWidget(0, len(headings))
    grid.setHorizontalHeaderLabels(headings)
    grid.verticalHeader().hide()
    grid.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    grid.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    grid.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    grid.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    grid.horizontalHeader().setStretchLastSection(True)
    return grid


def fill(grid, rows):
    grid.setRowCount(len(rows))
    for i, values in enumerate(rows):
        for j, text in enumerate(values):
            cell = QTableWidgetItem(str(text))
            cell.setToolTip(str(text))
            grid.setItem(i, j, cell)


def entries(widget, options, key=None):
    widget.blockSignals(True)
    widget.clear()
    for title, value in options:
        widget.addItem(title, value)
    if widget.count():
        widget.setCurrentIndex(max(0, widget.findData(key)))
    widget.blockSignals(False)


def paragraph(layout):
    label = QLabel()
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    layout.addWidget(label)
    return label


class VariantDialog(QDialog):
    def __init__(self, window, key="", index=0, parent=None):
        super().__init__(parent or window)
        self.project = window.project
        self.setWindowTitle("Net variants and hypotheses")
        self.resize(1270, 755)
        self.base = None
        self.models = []
        self.current_questions = []
        self.report = None
        self.stale = ""
        self.history_offset = 0
        self.focus_job = key
        self.focus_index = index
        root = QVBoxLayout(self)
        source = controls(root)
        source.addWidget(QLabel("New study from"))
        self.jobs = combo([])
        source.addWidget(self.jobs, 1)
        source.addWidget(QLabel("Region"))
        self.index = number(1, 1, 1)
        source.addWidget(self.index)
        self.new_name = QLineEdit()
        self.new_name.setPlaceholderText("Study name")
        source.addWidget(self.new_name)
        button(source, "Create A / B", self.create)
        row = controls(root)
        row.addWidget(QLabel("Saved study"))
        self.studies = combo([])
        row.addWidget(self.studies, 1)
        button(row, "Reload", self.reload)
        self.export_btn = button(row, "Export comparison…", self.export)
        self.status = paragraph(root)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)
        page = QWidget()
        self.tabs.addTab(page, "Compare and review")
        main = QVBoxLayout(page)
        main.setContentsMargins(2, 5, 2, 2)
        split = QSplitter()
        main.addWidget(split)
        left = QWidget()
        split.addWidget(left)
        sidebar = QVBoxLayout(left)
        sidebar.setContentsMargins(0, 0, 4, 0)
        self.summary = table(["Variant", "Nets", "Open", "Checks", "Conflicts"])
        self.summary.setMinimumHeight(83)
        self.summary.setMaximumHeight(160)
        sidebar.addWidget(self.summary)
        self.stats = paragraph(sidebar)
        row = controls(sidebar)
        row.addWidget(QLabel("Questions"), 1)
        self.custom = button(row, "Add question…", self.add)
        self.questions = table(["ID", "Question", "Score"])
        sidebar.addWidget(self.questions, 1)
        self.rank = paragraph(sidebar)

        center = QWidget()
        split.addWidget(center)
        layout = QVBoxLayout(center)
        layout.setContentsMargins(2, 0, 2, 0)
        row = controls(layout)
        self.next_btn = button(row, "Best inspection site", self.best)
        button(row, "Zoom", self.zoom)
        button(row, "Fit", self.fit)
        self.mode = combo(["Mask overlay + site", "Grayscale + site", "Grayscale without marks"])
        layout.addWidget(self.mode)
        self.mode.currentIndexChanged.connect(self.redraw)
        self.view = SourceView()
        self.view.setStyleSheet("background: #151c26")
        self.view.pointPicked.connect(self.pick)
        layout.addWidget(self.view, 1)
        self.position = paragraph(layout)
        self.explain = paragraph(layout)

        right = QWidget()
        right.setMinimumWidth(296)
        split.addWidget(right)
        editor = QVBoxLayout(right)
        editor.setContentsMargins(4, 0, 0, 0)
        editor.addWidget(QLabel("Selected model"))
        self.models_box = combo([])
        editor.addWidget(self.models_box)
        self.answers = QPlainTextEdit()
        self.answers.setReadOnly(True)
        self.answers.setMaximumHeight(150)
        editor.addWidget(self.answers, 1)
        group = QGroupBox("Model assumption")
        editor.addWidget(group)
        model = QVBoxLayout(group)
        self.choice = combo([])
        model.addWidget(self.choice)
        self.note = QLineEdit()
        self.note.setPlaceholderText("Reason for this revision")
        model.addWidget(self.note)
        row = controls(model)
        self.save_btn = button(row, "Save revision", self.save)
        self.fork_btn = button(row, "Fork variant…", self.fork)
        group = QGroupBox("Observation shared by all models")
        editor.addWidget(group)
        obs = QVBoxLayout(group)
        self.known = paragraph(obs)
        self.observed = combo([])
        obs.addWidget(self.observed)
        self.evidence = QLineEdit()
        self.evidence.setPlaceholderText("Describe the independent evidence")
        obs.addWidget(self.evidence)
        self.record_btn = button(obs, "Record observation", self.observe)
        explanation = paragraph(editor)
        explanation.setText(
            "Structural checks only. Editing a model leaves all accepted project links unchanged."
        )
        split.setSizes([421, 485, 316])
        split.setStretchFactor(1, 1)

        versions = QWidget()
        self.tabs.addTab(versions, "Netlist and revisions")
        versions_layout = QVBoxLayout(versions)
        row = controls(versions_layout)
        self.archive_model = combo([])
        row.addWidget(self.archive_model, 1)
        self.rev = combo([])
        row.addWidget(self.rev, 1)
        self.save_json = button(row, "Export netlist…", self.export_model)
        self.simulate_btn = button(row, "Simulate…", self.simulate)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        versions_layout.addWidget(self.details)
        journal = QWidget()
        self.tabs.addTab(journal, "Accepted net history")
        history = QVBoxLayout(journal)
        row = controls(history)
        self.net_id = QLineEdit()
        self.net_id.setPlaceholderText("All IDs or net_0001")
        row.addWidget(self.net_id, 1)
        button(row, "Find", self.find)
        self.prev = button(row, "Newer", lambda: self.browse(-50))
        self.older = button(row, "Older", lambda: self.browse(50))
        self.log = table(
            ["Net ID", "Revision", "Event", "Predecessors", "Successors", "Members", "UTC"]
        )
        history.addWidget(self.log)
        self.history_text = QPlainTextEdit()
        self.history_text.setReadOnly(True)
        history.addWidget(self.history_text)
        self.log.currentCellChanged.connect(self.describe_history)
        self.studies.currentIndexChanged.connect(self.load)
        self.jobs.currentIndexChanged.connect(self.source)
        self.summary.cellClicked.connect(self.choose_model)
        self.models_box.currentIndexChanged.connect(self.model_changed)
        self.questions.currentCellChanged.connect(self.select)
        self.archive_model.currentIndexChanged.connect(self.revisions)
        self.rev.currentIndexChanged.connect(self.show_model)
        self.reload()
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)

    def source(self, *_):
        key = self.jobs.currentData()
        self.index.setEnabled(bool(key))
        self.index.setMaximum(self.done_counts.get(key, 1))
        self.index.setValue(self.focus_index + 1 if self.focus_job == key else 1)

    def reload(self, study_id="", variant_id="", qid=""):
        old = self.jobs.currentData() if self.jobs.count() else self.focus_job
        scans = jobs.recent(self.project, 100, "active")
        scans += [dict(r, layer="Multilayer / "+r["reference"], done=1)
                  for r in jobs.recent(self.project, 100, "multilayer") if r["status"]=="completed"]
        if old and not any(r["job_id"] == old for r in scans):
            prior = jobs.get(self.project, old)
            if prior["kind"] == "multilayer":
                prior.update(layer="Multilayer / "+prior["reference"], done=1)
            scans.insert(0, prior)
        self.done_counts = {r["job_id"]: r["done"] for r in scans if r["done"]}
        options = [
            (f"{r['layer']}   ·   {r['job_id'][:8]}   ·   {r['done']} regions", r["job_id"])
            for r in scans
            if r["done"]
        ] + [("Accepted traces and vias", "")]
        entries(self.jobs, options, old if self.jobs.count() or old else options[0][1])
        self.source()
        studies = variants.recent(self.project, 100)
        chosen = study_id or self.studies.currentData()
        if not chosen and self.focus_job:
            chosen = next(
                (
                    s["study_id"]
                    for s in studies
                    if s["job_id"] == self.focus_job and s["index"] == self.focus_index
                ),
                None,
            )
        options = [
            (f"{s['name']}   ·   {s['study_id'][:8]}   ·   {s['source']}", s["study_id"])
            for s in studies
        ]
        if self.focus_job and not chosen:
            options.insert(0, ("Create a study for the selected scan region", ""))
        entries(self.studies, options, chosen)
        self.load(variant_id=variant_id, qid=qid)
        self.find()

    def create(self):
        key = self.jobs.currentData()
        index = self.index.value() - 1
        name = self.new_name.text().strip() or (
            f"Scan {key[:8]} / {index + 1}" if key else "Accepted graph"
        )
        result = variants.create(self.project, name, key, index, "GUI")
        self.new_name.clear()
        self.load_study(result["study_id"])

    def load_study(self, ident):
        self.focus_job = self.jobs.currentData()
        self.focus_index = self.index.value() - 1
        self.reload(ident)
        self.tabs.setCurrentIndex(0)

    def load(self, *_, variant_id="", qid=""):
        self.base = self.report = None
        self.models = []
        self.stale = ""
        key = self.studies.currentData()
        if key:
            try:
                self.base, self.models, self.stale = variants.read(self.project, key)
                self.report = logic.compare(self.base, self.models)
            except (ValueError, OSError, sqlite3.Error) as exc:
                self.stale = str(exc)
        self.custom.setEnabled(bool(self.base and not self.stale))
        self.simulate_btn.setEnabled(bool(self.base and not self.stale))
        self.export_btn.setEnabled(bool(self.base))
        self.tabs.setTabEnabled(1, bool(self.base))
        options = [(f"{m['name']}  ·  r{m['revision']}", m["id"]) for m in self.models]
        entries(self.models_box, options, variant_id)
        entries(self.archive_model, options, variant_id)
        self.summary.setRowCount(0)
        self.questions.blockSignals(True)
        self.questions.setRowCount(0)
        self.current_questions = []
        self.changes = {}
        self.rank.clear()
        self.stats.clear()
        self.next_btn.setEnabled(False)
        if self.base:
            b = self.base
            r = self.report
            self.status.setText(
                self.stale
                or f"{b['name']}   ·   {len(b['nodes'])} terminals   ·   {len(b['devices'])} transistors   ·   {len(b['questions'])} questions   ·   {len(logic.observations(b))} observations"
            )
            fill(
                self.summary,
                [
                    (m["name"], m["nets"], m["open"], m["matches"], len(m["conflicts"]))
                    for m in r["variants"]
                ],
            )
            self.changes = {q["id"]: q for q in r["differences"]}
            self.current_questions = sorted(
                b["questions"], key=lambda q: -self.changes.get(q["id"], {}).get("score", 0)
            )
            rows = []
            for q in self.current_questions:
                score = self.changes.get(q["id"], {}).get("score", 0)
                rows.append(
                    [
                        q["id"],
                        q["kind"] + "  " + " / ".join(q["ends"]),
                        f"{score:.2f}" if score else "—",
                    ]
                )
            fill(self.questions, rows)
            self.next_btn.setEnabled(bool(r["next_site"] and not self.stale))
            self.stats.setText(
                f"{r['eligible']} of {len(self.models)} models without conflicts. {len(r['differences'])} differing assumptions or predictions."
            )
            self.rank.setText(
                "Score ranks how well an observation could separate the remaining models. It is not a probability."
                if r["next_site"]
                else "No unanswered question separates the remaining models."
            )
        else:
            self.status.setText(
                self.stale
                or "Select a completed scan region or the accepted graph, then choose Create A / B."
            )
        self.questions.blockSignals(False)
        target = next((i for i, q in enumerate(self.current_questions) if q["id"] == qid), 0)
        if self.current_questions:
            self.questions.selectRow(target)
        else:
            self.select()
        self.revisions()

    def selected(self):
        row = self.questions.currentRow()
        return self.current_questions[row] if 0 <= row < len(self.current_questions) else None

    def choose_model(self, i, *_):
        self.models_box.setCurrentIndex(i)

    def model_changed(self, *_):
        i = self.models_box.currentIndex()
        if i >= 0:
            self.archive_model.setCurrentIndex(i)
            self.summary.selectRow(i)
        self.assumption()

    def select(self, *_):
        self.view.scene().clear()
        self.view.roi = None
        self.position.clear()
        self.explain.clear()
        self.known.clear()
        self.answers.clear()
        self.evidence.clear()
        self.note.clear()
        q = self.selected()
        enabled = bool(q and not self.stale)
        for b in (self.save_btn, self.fork_btn, self.record_btn, self.choice, self.observed):
            b.setEnabled(enabled)
        if not q:
            self.position.setText("Create a study or add a question to start reviewing.")
            return
        obs = logic.observations(self.base).get(q["id"])
        self.known.setText(
            ("Recorded · " + obs["answer"] + " · " + obs["note"])
            if obs
            else "No observation recorded"
        )
        opts = [(c, c) for c in q["choices"]]
        entries(
            self.observed,
            [("Select observed result", None), *opts]
            + ([("Withdraw observation", "")] if obs else []),
        )
        self.assumption()
        lines = []
        for m, row in zip(self.models, self.report["variants"]):
            lines.append(f"{m['name']}   →   {m['answers'].get(q['id'], 'open')}")
            lines.extend(c["reason"] for c in row["conflicts"] if c["question"] == q["id"])
        self.answers.setPlainText("\n".join(lines))
        self.position.setText(
            f"{q['id']}  ·  {q['layer']}   x {q['point'][0]:.1f}   y {q['point'][1]:.1f}\n{q['note']}"
        )
        self.redraw()

    def redraw(self, *_):
        q = self.selected()
        if self.stale or not q:
            return
        try:
            mode = ("overlay", "marked", "plain")[self.mode.currentIndex()]
            meta, im = variants.preview(self.project, self.base, q, mode)
            keep = self.view.roi == meta["roi"] and not self.view.auto_fit
            center = self.view.mapToScene(self.view.viewport().rect().center())
            transform = self.view.transform()
            self.view.set_source(png_bytes(im), meta["roi"], meta["roi"][2:])
            if keep:
                self.view.setTransform(transform)
                self.view.centerOn(center)
                self.view.auto_fit = False
            self.explain.setText(
                "Unmarked display of the scan input."
                if mode == "plain"
                else "Yellow ring = inspection site. Lines are visual guides. Click nearby to select a question."
            )
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.explain.setText(str(exc))

    def assumption(self):
        q = self.selected()
        if not q:
            return
        i = self.models_box.currentIndex()
        self.summary.selectRow(i)
        answer = self.models[i]["answers"].get(q["id"], "")
        entries(self.choice, [("Open", "")] + [(c, c) for c in q["choices"]], answer)
        self.note.clear()

    def zoom(self):
        q = self.selected()
        if not q or not self.view.roi:
            return
        x, y = self.view.roi[:2]
        u, v = q["point"]
        self.view.auto_fit = False
        self.view.fitInView(u - x - 72, v - y - 72, 144, 144, Qt.AspectRatioMode.KeepAspectRatio)

    def fit(self):
        if self.view.roi:
            self.view.auto_fit = True
            self.view.fitInView(self.view.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def pick(self, x, y):
        q = self.selected()
        if q:
            choices = [
                ((r["point"][0] - x) ** 2 + (r["point"][1] - y) ** 2, i)
                for i, r in enumerate(self.current_questions)
                if r["layer"] == q["layer"]
            ]
            if choices:
                self.questions.selectRow(min(choices)[1])

    def best(self):
        self.questions.selectRow(0)
        self.zoom()

    def save(self, fork_name=""):
        m = self.models[self.models_box.currentIndex()]
        q = self.selected()
        result = variants.edit(
            self.project,
            self.base["id"],
            m["id"],
            m["revision"],
            {q["id"]: self.choice.currentData()},
            self.note.text(),
            fork_name,
            "GUI",
            self.base["revision"],
        )
        self.load(variant_id=result["id"], qid=q["id"])

    def fork(self):
        name, ok = QInputDialog.getText(
            self, "Fork variant", "Name for the new variant with the selected choice"
        )
        if ok:
            self.save(variants.check_text(name))

    def observe(self):
        answer = self.observed.currentData()
        if answer is None:
            raise ValueError("Select the independently observed result")
        key = self.selected()["id"]
        variants.update(
            self.project,
            self.base["id"],
            self.base["revision"],
            "observation",
            question_id=key,
            answer=answer,
            note=self.evidence.text(),
            actor="GUI",
        )
        self.load(variant_id=self.models_box.currentData(), qid=key)

    def add(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("New structural question")
        form = QFormLayout(dialog)
        kind = combo(["link", "polarity"])
        form.addRow("Question", kind)
        keys = list(self.base["nodes"])
        a, b = combo(keys), combo(keys)
        if len(keys) > 1:
            b.setCurrentIndex(1)
        form.addRow("First terminal / output", a)
        form.addRow("Second terminal", b)
        kind.currentIndexChanged.connect(lambda i: b.setEnabled(i == 0))
        note = QLineEdit()
        form.addRow("Reason", note)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        ends = [a.currentText(), b.currentText()] if b.isEnabled() else [a.currentText()]
        result = variants.update(
            self.project,
            self.base["id"],
            self.base["revision"],
            kind.currentText(),
            ends=ends,
            note=note.text(),
            actor="GUI",
        )
        self.load(variant_id=self.models_box.currentData(), qid=result["item"]["id"])

    def revisions(self, *_):
        self.details.clear()
        if not self.base:
            return
        try:
            records = variants.history(
                self.project, self.base["id"], self.archive_model.currentData(), 100
            )
            entries(
                self.rev,
                [("Latest with current evidence", 0)]
                + [(f"Revision {m['revision']}  ·  {m['actor']}", m["revision"]) for m in records],
            )
            self.show_model()
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.details.setPlainText(str(exc))

    def simulate(self):
        from circuit_store import from_variant
        from circuit_ui import open_circuit
        snapshot = from_variant(self.project, self.base["id"], self.archive_model.currentData(),
                                self.rev.currentData() or None)
        open_circuit(self.parent(), snapshot, self)

    def model_data(self):
        return variants.export(
            self.project,
            self.base["id"],
            self.archive_model.currentData(),
            self.rev.currentData() or None,
        )

    def show_model(self, *_):
        if not self.base:
            return
        try:
            data = self.model_data()
            m = data["variant"]
            s = data["netlist"]
            lines = [
                f"{m['name']}   ·   revision {m['revision']}   ·   {m['actor']}   ·   {m['at']}",
                m["note"],
            ]
            if m["parent"]:
                lines.append(f"Based on {m['parent']['id'][:8]} r{m['parent']['revision']}")
            if data["stale"]:
                lines.append(data["stale"])
            lines += ["", "CHECKS"]
            lines += [f"{c['question']}   {c['reason']}" for c in s["conflicts"]]
            lines += s["warnings"]
            lines += [f"{c['question']}   {c['state']}   {c['note']}" for c in s["checks"]]
            lines += ["Open questions   " + ", ".join(s["open_questions"]), "", "PROPOSED NETS"]
            lines += [f"{n['id']}   ·   " + ", ".join(n["terminals"]) for n in s["nets"]]
            lines += ["", "DEVICES"]
            lines += [
                f"{d['id']}   ·   {d['kind']}   "
                + "   ".join(f"{p}={n}" for p, n in d["pins"].items())
                for d in s["devices"]
            ]
            lines += ["", "ASSUMPTIONS"]
            lines += [f"{k}   {v}" for k, v in m["answers"].items()]
            self.details.setPlainText("\n".join(lines))
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.details.setPlainText(str(exc))

    def write_json(self, title, name, data):
        path, _ = QFileDialog.getSaveFileName(self, title, name, "JSON (*.json)")
        if path:
            Path(path).write_text(
                json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8"
            )

    def export(self):
        comparison = dict(self.report)
        if self.stale:
            comparison["next_site"] = None
        self.write_json(
            "Export model comparison",
            "Net-variants-" + self.base["id"][:8] + ".json",
            dict(
                study=self.base,
                models=self.models,
                comparison=comparison,
                stale=self.stale,
                electrically_verified=False,
            ),
        )

    def export_model(self):
        result = self.model_data()
        self.write_json(
            "Export structural netlist", "Netlist-" + result["variant"]["id"][:8] + ".json", result
        )

    def find(self):
        self.history_offset = 0
        self.browse(0)

    def browse(self, step):
        self.history_offset = max(0, self.history_offset + step)
        with jobs.connection(self.project) as db:
            rows = net_history.history(db, self.net_id.text().strip(), 51, self.history_offset)
        self.log.blockSignals(True)
        self.records = rows[:50]
        fill(
            self.log,
            [
                (
                    r["net_id"],
                    r["revision"],
                    r["event"],
                    ", ".join(r["predecessors"]),
                    ", ".join(r["successors"]),
                    len(r["members"]),
                    r["at"][:19],
                )
                for r in self.records
            ],
        )
        self.log.blockSignals(False)
        self.prev.setEnabled(self.history_offset > 0)
        self.older.setEnabled(len(rows) > 50)
        if self.records:
            self.log.selectRow(0)
        self.describe_history()

    def describe_history(self, *_):
        i = self.log.currentRow()
        self.history_text.setPlainText(
            json.dumps(self.records[i], indent=2, ensure_ascii=False)
            if 0 <= i < len(self.records)
            else "No entries. The accepted graph has its own net history."
        )
