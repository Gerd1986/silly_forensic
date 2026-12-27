"""Desktop setup, routing and review of registered multilayer drafts."""

import csv
from html import escape
import json
from pathlib import Path
import re
import sqlite3

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QHeaderView,
    QLabel,
    QLineEdit,
    QProgressBar,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)
from analysis_job_ui import number
from net_ui import table, fill, entries, paragraph
from stack_ui import controls, button, visible, view_image
from pairing_ui import SourceView
import analysis_jobs as jobs
import multilayer_jobs as ml
import multilayer_graph as graph
import multilayer_view as view


def box(items):
    q = QComboBox()
    q.addItems(items)
    q.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    q.setMinimumContentsLength(7)
    return q


def defaults(names, reference):
    lower = {n.lower().replace(" ", ""): n for n in names}
    order = [reference] if reference else []
    m = re.fullmatch(r"m(?:etal)?([0-9]+)", reference.lower().replace(" ", ""))
    first = int(m[1]) + 1 if m else 1
    for i in range(first, first + 5):
        n = lower.get("m" + str(i), lower.get("metal" + str(i)))
        if not n or n in order:
            break
        order.append(n)
    if len(names) == 2 and len(order) == 1:
        order.extend(n for n in names if n != reference)
    return order


class ScanSetup(QDialog):
    def __init__(self, parent, active_id="", index=0):
        super().__init__(parent)
        self.window = parent.window
        self.project = parent.project
        self.setWindowTitle("New multilayer scan")
        self.resize(790, 600)
        self.key = ""
        root = QVBoxLayout(self)
        self.names = []
        with jobs.connection(self.project) as db:
            self.names = [r[0] for r in db.execute("SELECT name FROM layers ORDER BY name")]
        if len(self.names) < 2:
            raise ValueError("Load at least two conducting layers")
        scans = [r for r in jobs.recent(self.project, 100, "active") if r["done"]]
        if active_id and not any(r["job_id"] == active_id for r in scans):
            scans.insert(0, jobs.get(self.project, active_id))
        self.scans = {r["job_id"]: r for r in scans}
        top = controls(root)
        top.addWidget(QLabel("Input"))
        self.source = QComboBox()
        entries(
            self.source,
            [("Image layers", "")]
            + [(f"Active   {s['layer']}   ·   {k[:8]}", k) for k, s in self.scans.items()],
            active_id,
        )
        top.addWidget(self.source, 1)
        top.addWidget(QLabel("Active region"))
        self.index = number(1, 256, index + 1)
        top.addWidget(self.index)
        paragraph(root).setText(
            "Choose adjacent conductors from bottom to top. The first layer is the reference. Leave a via mask blank for detection or select a bright mask for the transition to the next row."
        )
        self.grid = QTableWidget(6, 4)
        self.grid.setHorizontalHeaderLabels(
            ["Conductor", "Polarity", "Native cutoff", "Via mask to next"]
        )
        self.grid.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.grid.setMinimumHeight(232)
        self.rows = []
        for i in range(6):
            layer = box(([""] if i else []) + self.names)
            polarity = box(["bright", "dark", "auto"])
            cutoff = number(-1, 65535, -1)
            cutoff.setSpecialValueText("Automatic")
            via = box([""] + self.names)
            via.setToolTip(
                "Blank uses project evidence and the selected contact detection settings."
            )
            if i == 5:
                via.setEnabled(False)
            for col, q in enumerate([layer, polarity, cutoff, via]):
                self.grid.setCellWidget(i, col, q)
            self.rows.append((layer, polarity, cutoff, via))
        root.addWidget(self.grid)
        self.coords = []
        row = controls(root)
        for label in ("X", "Y", "Width", "Height"):
            row.addWidget(QLabel(label))
            q = number(0, 1000000000, 0)
            self.coords.append(q)
            row.addWidget(q)
        self.visible = button(row, "Visible region", self.rectangle)
        self.note = paragraph(root)
        row = controls(root)
        self.min_area = number(1, 100000, 12)
        self.tolerance = QDoubleSpinBox()
        self.tolerance.setRange(0.25, 24.0)
        self.tolerance.setValue(3.0)
        for text, q in [("Min area px²", self.min_area), ("Tolerance px", self.tolerance)]:
            row.addWidget(QLabel(text))
            row.addWidget(q)
        self.spots = QCheckBox("Detect contact peaks")
        self.spots.setChecked(True)
        row.addWidget(self.spots)
        self.identical = QCheckBox("Identical pixel grids")
        self.identical.setToolTip(
            "Only for already aligned images. Bypasses all saved transformations."
        )
        row.addWidget(self.identical)
        row = controls(root)
        row.addStretch()
        button(row, "Cancel", self.reject)
        button(row, "Start scan", self.start)
        self.source.currentIndexChanged.connect(self.configure)
        self.index.valueChanged.connect(self.rectangle)
        self.rows[0][0].currentIndexChanged.connect(self.rectangle)
        self.configure()

    def configure(self, *_):
        scan = self.scans.get(self.source.currentData())
        name = scan["layer"] if scan else self.window.current_layer
        if name not in self.names:
            name = next((n for n in self.names if n.lower() == "poly"), self.names[0])
        order = defaults(self.names, name)
        for i, row in enumerate(self.rows):
            row[0].blockSignals(True)
            row[0].setCurrentText(order[i] if i < len(order) else "")
            row[0].blockSignals(False)
            row[3].setCurrentIndex(0)
        self.index.setEnabled(bool(scan))
        self.index.setMaximum(scan["done"] if scan else 1)
        for w in [*self.rows[0][:3], *self.coords, self.visible]:
            w.setEnabled(not scan)
        self.rectangle()

    def rectangle(self, *_):
        try:
            if self.source.currentData():
                from active_scan import load

                with jobs.connection(self.project) as db:
                    roi = load(db, self.source.currentData(), self.index.value() - 1)[0]["roi"]
                text = "Using Poly, diffusion and transistor terminals from this Active region."
            else:
                roi = visible(self.window, self.rows[0][0].currentText())
                text = "Use 8–1536 px per side. Zoom in or edit the rectangle for larger images."
            for q, v in zip(self.coords, roi):
                q.setValue(v)
            self.note.setText(text)
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.note.setText(str(exc))

    def start(self):
        rows = [r for r in self.rows if r[0].currentText()]
        if (
            rows != self.rows[: len(rows)]
            or rows[-1][3].currentText()
            or any(r[3].currentText() for r in self.rows[len(rows) :])
        ):
            raise ValueError(
                "Fill adjacent rows without gaps. Leave the last layer's via mask empty."
            )
        job = jobs.submit(
            self.project,
            ml.KIND,
            layers=[q[0].currentText() for q in rows],
            polarities=[q[1].currentText() for q in rows],
            levels=[None if q[2].value() < 0 else q[2].value() for q in rows],
            via_masks=[q[3].currentText() for q in rows[:-1]],
            roi=[q.value() for q in self.coords],
            auto_spots=self.spots.isChecked(),
            same_grid=self.identical.isChecked(),
            min_area=self.min_area.value(),
            tolerance=self.tolerance.value(),
            active_job_id=self.source.currentData(),
            active_index=self.index.value() - 1,
        )
        self.key = job["job_id"]
        self.accept()


class MultilayerDialog(QDialog):
    def __init__(self, window, key="", parent=None):
        super().__init__(parent or window)
        self.window = window
        self.project = window.project
        self.setWindowTitle("Multilayer nets")
        self.resize(1250, 788)
        self.data = None
        self.images = []
        self.key = ""
        self.net_id = self.link_id = ""
        self.highlight = []
        self.selected_point = ""
        root = QVBoxLayout(self)
        top = controls(root)
        button(top, "New scan…", self.new)
        self.runs = QComboBox()
        top.addWidget(self.runs, 1)
        button(top, "Refresh", lambda: self.reload(self.key))
        self.only = QCheckBox("Reviewed links only")
        top.addWidget(self.only)
        self.variants = button(top, "Net variants…", self.study)
        self.simulate_btn = button(top, "Simulate…", self.simulate)
        self.export_btn = button(top, "Export…", self.export)
        self.progress = QProgressBar()
        self.progress.setFixedHeight(15)
        root.addWidget(self.progress)
        self.status = paragraph(root)
        split = QSplitter()
        root.addWidget(split, 1)
        left = QWidget()
        split.addWidget(left)
        layout = QVBoxLayout(left)
        layout.setContentsMargins(0, 0, 6, 0)
        row = controls(layout)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Find net, pin, via, layer or component")
        row.addWidget(self.filter)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        self.nets = table(["Net", "Layers", "Vias", "Terminals", "Edge"])
        self.sites = table(["Site", "Layer pair", "State", "Evidence", "Δ px"])
        self.devices = table(["Device", "Gate", "Bank A", "Bank B"])
        self.material = table(["ID", "Layer", "Material", "Area px²", "Net"])
        self.log = table(["Revision", "Site", "Decision", "By", "Time (UTC)", "Note"])
        self.tables = [self.nets, self.sites, self.devices, self.material, self.log]
        for name, t in zip(["Nets", "Vias", "Devices", "Conductors", "History"], self.tables):
            self.tabs.addTab(t, name)
            t.currentCellChanged.connect(self.selected)
        self.details = paragraph(layout)
        self.details.setMinimumHeight(60)
        self.note = QLineEdit()
        self.note.setPlaceholderText("Review note (optional)")
        layout.addWidget(self.note)
        row = controls(layout)
        self.review_buttons = [
            button(row, title, lambda d=d: self.review(d))
            for d, title in [
                ("accepted", "Accept link"),
                ("rejected", "Reject link"),
                ("reset", "Reset decision"),
            ]
        ]
        self.zoom = button(row, "Inspect site", self.inspect)
        right = QWidget()
        split.addWidget(right)
        layout = QVBoxLayout(right)
        layout.setContentsMargins(6, 0, 0, 0)
        row = controls(layout)
        self.layer = QComboBox()
        row.addWidget(self.layer, 1)
        self.plain = QCheckBox("Unmarked")
        row.addWidget(self.plain)
        button(row, "All nets", self.all_nets)
        button(row, "Fit", lambda: self.draw(fit=True))
        self.view = SourceView()
        layout.addWidget(self.view, 1)
        self.legend = paragraph(layout)
        self.legend.setTextFormat(Qt.TextFormat.RichText)
        self.pick_info = paragraph(layout)
        row = controls(layout)
        self.start_pin = QLineEdit()
        self.end_pin = QLineEdit()
        for title, q in [("From", self.start_pin), ("To", self.end_pin)]:
            row.addWidget(QLabel(title))
            q.setPlaceholderText("T1.A or L2.1")
            row.addWidget(q)
            button(row, "Use pick", lambda q=q: self.use(q))
        button(row, "Trace path", self.trace)
        self.path = paragraph(layout)
        self.path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.path.setMaximumHeight(90)
        split.setSizes([518, 710])
        self.timer = QTimer(self)
        self.timer.setInterval(850)
        self.timer.timeout.connect(self.poll)
        self.runs.currentIndexChanged.connect(self.choose)
        self.filter.textChanged.connect(self.populate)
        self.tabs.currentChanged.connect(self.selected)
        self.only.toggled.connect(self.read)
        self.layer.currentIndexChanged.connect(self.draw)
        self.plain.toggled.connect(self.draw)
        self.view.pointPicked.connect(self.pick)
        self.reload(key)
        self.timer.start()

    def new(self, active_id="", index=0):
        setup = ScanSetup(self, active_id, index)
        if setup.exec() == QDialog.DialogCode.Accepted:
            self.reload(setup.key)
        setup.deleteLater()

    def reload(self, key=""):
        rows = jobs.recent(self.project, 100, ml.KIND)
        if key and not any(r["job_id"] == key for r in rows):
            rows.insert(0, jobs.get(self.project, key))
        entries(
            self.runs,
            [
                (
                    f"{r['reference']}   ·   {r['job_id'][:8]}   ·   {r['created_at'][:16].replace('T', ' ')} UTC",
                    r["job_id"],
                )
                for r in rows
            ],
            key,
        )
        self.choose()

    def choose(self, *_):
        self.key = self.runs.currentData() or ""
        self.data = None
        self.images = []
        self.net_id = self.link_id = self.selected_point = ""
        self.highlight = []
        self.view.scene().clear()
        self.view.roi = None
        self.filter.clear()
        for t in self.tables:
            t.setRowCount(0)
        for q in (self.variants, self.simulate_btn, self.export_btn, self.zoom, *self.review_buttons):
            q.setEnabled(False)
        for q in (
            self.legend,
            self.details,
            self.pick_info,
            self.path,
            self.start_pin,
            self.end_pin,
            self.note,
        ):
            q.clear()
        self.progress.setValue(0)
        self.status.setToolTip("")
        self.status.setText(
            "Select New scan to reconstruct a region from image layers or an Active scan."
        )
        self.poll()

    def poll(self):
        if not self.key or self.data:
            return
        try:
            r = jobs.get(self.project, self.key)
            self.progress.setValue(round(r["percent"]))
            self.status.setText(r.get("error") or r["message"])
            if r["status"] == "completed":
                self.read()
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.status.setText(str(exc))

    def read(self, *_):
        if not self.key:
            return
        try:
            self.data = ml.read(self.project, self.key, self.only.isChecked())
            r = self.data
            if not self.images:
                self.images = view.rasters(self.project, r)
            s = r["summary"]
            warnings = r["warnings"]
            warning = (
                (
                    "\n"
                    + warnings[0]
                    + (
                        f"  (+{len(warnings) - 1} more, hover for details)"
                        if len(warnings) > 1
                        else ""
                    )
                )
                if warnings
                else ""
            )
            self.status.setText(
                f"Nets {s['nets']}   ·   Across layers {s['multilayer']}   ·   Joined sites {s['enabled']}/{s['links']}   ·   "
                f"Devices {s['devices']}   ·   Revision {r['revision']}     "
                + (r["stale"] or "Draft · accepted project links unchanged")
                + warning
            )
            self.status.setToolTip("\n".join(r["warnings"]))
            self.variants.setEnabled(not r["stale"] and not self.only.isChecked())
            self.simulate_btn.setEnabled(not r["stale"])
            self.export_btn.setEnabled(True)
            opts = [("All layers", "")] + [(n, n) for n in r["layers"]]
            entries(self.layer, opts, self.layer.currentData())
            self.legend.setText(
                "   ".join(
                    f'<b style="color:rgb{color}">■</b> {escape(name)}'
                    for name, color in zip(r["layers"], view.PALETTE)
                )
                + (
                    f'   <b style="color:rgb{view.DIFFUSION}">■</b> OD'
                    if r["settings"]["active_job_id"]
                    else ""
                )
                + "   ·   White ring marks the selected site"
            )
            self.path.clear()
            self.populate()
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.status.setText(str(exc))

    def populate(self, *_):
        r = self.data
        if not r:
            return
        term = self.filter.text().strip().casefold()
        records = [
            r["nets"],
            r["links"],
            r["devices"],
            [dict(v, id=k) for k, v in r["components"].items()],
            list(reversed(r["history"])),
        ]

        def values(i, p):
            if i == 0:
                return [
                    p["id"],
                    " / ".join(p["layers"]),
                    len(p["links"]),
                    ", ".join(p["pins"]) or "—",
                    "yes" if p["border"] else "",
                ]
            if i == 1:
                return [
                    p["id"],
                    " / ".join(p["pair"]),
                    p["state"],
                    p["evidence"]["kind"],
                    f"{p['separation_px']:.2f}",
                ]
            if i == 2:
                return [p["id"], *[p["pins"][k] or "—" for k in "GAB"]]
            if i == 3:
                return [p["id"], p["layer"], p["kind"], p["area_px"], r["assignments"][p["id"]]]
            return [
                p["revision"],
                p["link_id"],
                p["decision"],
                p["actor"],
                p["at"][:19].replace("T", " "),
                p["note"],
            ]

        self.records = []
        for i, grid in enumerate(self.tables):
            rows = [
                p
                for p in records[i]
                if not term
                or term in str(values(i, p)).casefold()
                or (i < 2 and term in str(p).casefold())
            ]
            self.records.append(rows)
            grid.blockSignals(True)
            grid.clearSelection()
            grid.setCurrentCell(-1, -1)
            fill(grid, [values(i, p) for p in rows])
            if rows:
                current = next(
                    (k for k, p in enumerate(rows) if i == 1 and p["id"] == self.link_id), 0
                )
                grid.selectRow(current)
            grid.blockSignals(False)
        self.selected()

    def selected(self, *_):
        if not self.data:
            return
        self.net_id = self.link_id = ""
        self.highlight = []
        self.details.clear()
        self.zoom.setEnabled(False)
        for q in self.review_buttons:
            q.setEnabled(False)
        i = self.tabs.currentIndex()
        row = self.tables[i].currentRow()
        if row < 0 or row >= len(self.records[i]):
            self.draw()
            return
        obj = self.records[i][row]
        if i == 0:
            self.net_id = obj["id"]
            self.details.setText(
                "Conductors   "
                + ", ".join(obj["components"][:15])
                + "\nContact sites   "
                + (", ".join(obj["links"][:12]) or "—")
            )
        elif i in (1, 4):
            edge = (
                obj if i == 1 else next(e for e in self.data["links"] if e["id"] == obj["link_id"])
            )
            self.link_id = edge["id"]
            self.details.setText(
                f"{self.link_id}   {' ↔ '.join(k or '—' for k in edge['ends'])}   ·   X {edge['xy'][0]:.1f}   Y {edge['xy'][1]:.1f}\n"
                + (", ".join(edge["issues"]) or "Unique conductor on each side")
                + (
                    "   ·   " + obj["note"]
                    if i == 4
                    else "   ·   " + edge["review"]["note"]
                    if edge["review"]
                    else ""
                )
            )
            self.zoom.setEnabled(True)
            for q in self.review_buttons:
                q.setEnabled(i == 1 and not self.data["stale"] and edge["initial"] != "blocked")
        elif i == 2:
            self.highlight = [v["component"] for v in obj["terminals"].values() if v["component"]]
            self.details.setText(
                "   ·   ".join(
                    f"{obj['id']}.{k}  {v['component'] or '—'}" for k, v in obj["terminals"].items()
                )
            )
        elif i == 3:
            self.highlight = [obj["id"]]
            self.selected_point = obj["id"]
            self.details.setText(
                f"{obj['id']}  ·  {obj['layer']}   source X {obj['source_xy'][0]:.1f}   Y {obj['source_xy'][1]:.1f}   ·   {obj['area_px']} px²"
            )
        self.draw()

    def all_nets(self):
        self.net_id = self.link_id = ""
        self.highlight = []
        self.details.clear()
        for q in [self.zoom, *self.review_buttons]:
            q.setEnabled(False)
        self.tables[self.tabs.currentIndex()].setCurrentCell(-1, -1)
        self.draw(fit=True)

    def draw(self, *_, fit=False):
        if not self.data or not self.images:
            return
        meta, img = view.draw(
            self.data,
            self.images,
            self.layer.currentData() or "",
            self.net_id,
            self.link_id,
            self.plain.isChecked(),
            highlight=self.highlight,
        )
        keep = not fit and not self.view.auto_fit and self.view.roi == meta["roi"]
        old = self.view.transform()
        center = self.view.mapToScene(self.view.viewport().rect().center())
        view_image(self.view, img, None, meta["roi"])
        if keep:
            self.view.auto_fit = False
            self.view.setTransform(old)
            self.view.centerOn(center)

    def pick(self, x, y):
        if not self.data:
            return
        hits = view.locate(self.data, self.images, [x, y])
        layer = self.layer.currentData()
        hits = [h for h in hits if not layer or h["layer"] == layer]
        self.selected_point = hits[0]["component"] if len(hits) == 1 else ""
        self.pick_info.setText(
            "   ·   ".join(f"{h['layer']} {h['component']} → {h['net_id']}" for h in hits)
            or "No conductor at this pixel"
        )
        if len(hits) == 1:
            self.filter.clear()
            self.tabs.setCurrentIndex(0)
            for i, n in enumerate(self.records[0]):
                if n["id"] == hits[0]["net_id"]:
                    self.nets.selectRow(i)
                    break

    def use(self, field):
        if not self.selected_point:
            raise ValueError("Select one conductor or click a single layer.")
        field.setText(self.selected_point)

    def trace(self):
        if not self.data:
            return
        path = graph.route(self.data, self.start_pin.text().strip(), self.end_pin.text().strip())
        self.all_nets()
        self.highlight = path["components"]
        self.path.setText(
            "  →  ".join([path["source"], *[e["link_id"] for e in path["steps"]], path["target"]])
            if path["connected"]
            else "No path in the current draft"
        )
        self.draw()

    def inspect(self):
        if not self.link_id:
            return
        e = next(v for v in self.data["links"] if v["id"] == self.link_id)
        dlg = QDialog(self)
        dlg.setWindowTitle(f"{e['id']}   ·   {e['state']}   ·   {e['evidence']['kind']}")
        dlg.resize(870, 470)
        root = QVBoxLayout(dlg)
        row = controls(root)
        for i, name in enumerate(e["pair"]):
            layout = QVBoxLayout()
            row.addLayout(layout)
            u, v = e["source_xy"][i]
            layout.addWidget(QLabel(f"{name}   ·   source  {u:.2f} / {v:.2f}"))
            pane = SourceView()
            layout.addWidget(pane, 1)
            meta, img = view.draw(
                self.data, self.images, layer=name, link_id=self.link_id, plain=True, window=160
            )
            view_image(pane, img, None, meta["roi"])
            pane.mark(e["evidence"]["ab"[i]], name, True)
        paragraph(root).setText(
            "Registered source intensities    ·    "
            + (", ".join(e["issues"]) or "Check both landing areas before accepting a link.")
        )
        dlg.exec()
        dlg.deleteLater()

    def review(self, decision):
        ml.review(
            self.project,
            self.key,
            self.link_id,
            decision,
            self.data["revision"],
            self.note.text(),
            "GUI",
        )
        self.note.clear()
        self.read()

    def simulate(self):
        from circuit_store import from_job
        from circuit_ui import open_circuit
        bench = from_job(self.project, self.key, reviewed_only=self.only.isChecked())
        if bench["base"]["source"]["revision"] != self.data["revision"]:
            raise ValueError("Contact reviews changed. Refresh first.")
        open_circuit(self.window, bench, self)

    def study(self):
        import net_variants
        from net_ui import VariantDialog

        s = net_variants.create(self.project, "Stack " + self.key[:8], self.key, 0, "GUI")
        dlg = VariantDialog(self.window, self.key, 0, self)
        dlg.load_study(s["study_id"])
        dlg.exec()
        dlg.deleteLater()

    def export(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export current draft", f"nets-{self.key[:8]}.json", "JSON (*.json);;CSV (*.csv)"
        )
        if not path:
            return
        if path.lower().endswith(".csv"):
            with open(path, "w", encoding="utf-8-sig", newline="") as out:
                rows = csv.writer(out)
                rows.writerow(
                    [
                        "Net",
                        "Layers",
                        "Components",
                        "Pins",
                        "Via IDs",
                        "Open sites",
                        "ROI edge",
                        "Verified",
                    ]
                )
                for net in self.data["nets"]:
                    rows.writerow(
                        [
                            net["id"],
                            *[
                                " | ".join(net[k])
                                for k in ("layers", "components", "pins", "links", "open_sites")
                            ],
                            net["border"],
                            False,
                        ]
                    )
        else:
            Path(path).write_text(
                json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8"
            )

    def done(self, result):
        self.timer.stop()
        super().done(result)
