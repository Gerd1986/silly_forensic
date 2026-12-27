"""Interactive switch experiments. Original image and netlist data stay immutable."""

import json
from pathlib import Path
import sqlite3

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap, QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from analysis_job_ui import number
from image_regions import png_bytes
from net_ui import table, fill, entries, paragraph
from stack_ui import controls, button
from circuit_canvas import Canvas
from circuit_dialogs import OpenCircuit, EditSwitch, choice, finish
import circuit_drawing as draw
import circuit_store as store
import circuit_runs as runs
import switch_sim as sim


def section(tabs, title):
    panel = QWidget()
    tabs.addTab(panel, title)
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(5, 6, 5, 4)
    return layout


class CircuitDialog(QDialog):
    def __init__(self, window, bench=None, parent=None):
        super().__init__(parent or window)
        self.window = window
        self.project = window.project
        self.setWindowTitle("SiliconRE   ·   Schematic and simulation")
        self.resize(1340, 840)
        self.dirty = False
        self.busy = False
        self.focus_net = self.focus_device = ""
        self.frames = []
        self.compare_result = None
        root = QVBoxLayout(self)
        root.setSpacing(7)
        top = controls(root)
        open_btn = button(top, "Open source…", self.open_source)
        open_btn.setStyleSheet(
            "QPushButton {background:#146b77; color:white; padding:5px 12px; border:0; border-radius:4px; font-weight:600;}"
        )
        self.name = QLineEdit()
        self.name.setMaxLength(120)
        self.name.textEdited.connect(self.edited)
        top.addWidget(self.name, 1)
        self.version = QLabel()
        top.addWidget(self.version)
        button(top, "Save", self.save)
        button(top, "Save copy…", lambda: self.save(True))
        button(top, "Export…", self.export)
        self.source = paragraph(root)
        split = QSplitter()
        root.addWidget(split, 1)
        left = QWidget()
        split.addWidget(left)
        sidebar = QVBoxLayout(left)
        sidebar.setContentsMargins(0, 0, 4, 0)
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText("Find net ID, label, terminal or switch")
        sidebar.addWidget(self.search)
        self.tabs = QTabWidget()
        sidebar.addWidget(self.tabs, 1)
        netbox = section(self.tabs, "Nets")
        self.nets = table(["ID / label", "Level", "Drive", "Role"])
        netbox.addWidget(self.nets, 1)
        self.net_info = paragraph(netbox)
        form = QFormLayout()
        netbox.addLayout(form)
        self.alias = QLineEdit()
        self.alias.setMaxLength(48)
        self.alias.setPlaceholderText("Optional display name")
        form.addRow("Label", self.alias)
        self.drive = choice(
            form, "Drive", ["Z", "0", "1", "X", "pull0", "pull1", "clock", "clock_n"]
        )
        self.drive.setToolTip(
            "Z releases this net. 0 and 1 are strong sources. clock starts at 0 and flips every step."
        )
        row = controls(netbox)
        self.input = QCheckBox("Truth input")
        self.probe = QCheckBox("Probe")
        row.addWidget(self.input)
        row.addWidget(self.probe)
        row.addStretch()
        button(row, "Apply", self.apply_net)
        row = controls(netbox)
        for label, level in (("Low", "0"), ("High", "1"), ("Release", "Z")):
            button(row, label, lambda v=level: self.drive_net(v))
        button(row, "Toggle", self.toggle)
        mos = section(self.tabs, "Switches")
        self.switches = table(["ID", "Type", "State", "Gate"])
        mos.addWidget(self.switches, 1)
        self.mos_info = paragraph(mos)
        form = QFormLayout()
        mos.addLayout(form)
        self.kind = choice(form, "Type", sim.KINDS)
        row = controls(mos)
        self.disabled = QCheckBox("Disconnect switch")
        row.addWidget(self.disabled)
        button(row, "Apply", self.apply_switch)
        row = controls(mos)
        button(row, "Add…", lambda: self.edit_switch(False))
        button(row, "Rewire…", lambda: self.edit_switch(True))
        button(row, "Restore", self.restore)
        check = section(self.tabs, "Diagnostics")
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        check.addWidget(self.report, 1)
        self.source_btn = button(sidebar, "Inspect original position…", self.inspect)
        self.hint = paragraph(sidebar)
        self.hint.setText(
            "Only dots join crossing wires. Double-click an input to toggle. Drag a switch to move it. Scroll to zoom, drag to pan, right-click to fit."
        )
        right = QWidget()
        split.addWidget(right)
        main = QVBoxLayout(right)
        main.setContentsMargins(3, 0, 0, 0)
        bar = controls(main)
        button(bar, "Reset", self.reset)
        button(bar, "Step", lambda: self.advance(1))
        self.steps = number(1, 256, 8)
        self.steps.setToolTip("Number of additional samples")
        bar.addWidget(self.steps)
        button(bar, "Run", lambda: self.advance(self.steps.value()))
        button(bar, "Truth table", self.truth)
        button(bar, "Compare…", self.compare)
        bar.addStretch()
        button(bar, "Arrange", self.arrange)
        button(bar, "Fit", self.fit)
        self.status = paragraph(main)
        panes = QSplitter(Qt.Orientation.Vertical)
        main.addWidget(panes, 1)
        self.canvas = Canvas()
        panes.addWidget(self.canvas)
        self.output = QTabWidget()
        panes.addWidget(self.output)
        self.wave = Canvas(True)
        self.output.addTab(self.wave, "Signals")
        self.samples = table(["Step"])
        self.output.addTab(self.samples, "Samples")
        self.differences = table(["Inputs", "Current", "Other", "Result"])
        self.output.addTab(self.differences, "Comparison")
        self.output.setTabEnabled(2, False)
        self.footer = paragraph(main)
        split.setSizes([343, 951])
        split.setStretchFactor(1, 1)
        panes.setSizes([468, 189])
        panes.setStretchFactor(0, 3)
        panes.setStretchFactor(1, 1)
        self.tabs.currentChanged.connect(self.selected)
        self.nets.currentCellChanged.connect(self.selected)
        self.switches.currentCellChanged.connect(self.selected)
        self.samples.currentCellChanged.connect(self.scrub)
        self.search.textChanged.connect(self.populate)
        self.canvas.picked.connect(self.pick)
        self.canvas.toggled.connect(self.toggle)
        self.canvas.moved.connect(self.drag)
        self.wave.picked.connect(lambda kind, i: self.scrub(int(i)) if kind == "frame" else None)
        if bench is None:
            saved = store.recent(self.project, limit=1)
            bench = (
                store.read(self.project, saved[0]["circuit_id"]) if saved else store.example("nand")
            )
        self.load(bench)

    def load(self, bench):
        self.bench = bench
        self.compare_result = None
        self.output.setTabEnabled(2, False)
        self.name.setText(bench["name"])
        self.circuit = store.effective(bench)
        self.dirty = False
        self.busy = True
        self.focus_net = self.focus_device = ""
        self.search.clear()
        self.tabs.setCurrentIndex(0)
        self.output.setCurrentIndex(0)
        self.busy = False
        self.update_header()
        self.reset()
        self.fit()

    def update_header(self):
        b = self.bench
        s = b["base"]["source"]
        version = ("Revision " + str(b["revision"])) if b["revision"] else "Unsaved"
        self.version.setText(version + ("  •" if self.dirty else ""))
        note = s["kind"].capitalize()
        if s.get("job_id"):
            note += "   " + s["job_id"][:8]
        if "revision" in s:
            note += "   r" + str(s["revision"])
        if s.get("reviewed_only"):
            note += "   Reviewed contacts only"
        note += f"    |    {len(self.circuit['nets'])} nets    ·    {len(self.circuit['devices'])} switches    |    Ideal MOS model    ·    No calibrated timing"
        if b["stale"]:
            note += "\nHistorical snapshot   ·   " + b["stale"]
        self.source.setText(note)

    def edited(self, *_):
        self.dirty = True
        self.update_header()

    def confirm(self):
        if not self.dirty:
            return True
        options = QMessageBox.StandardButton
        reply = QMessageBox.question(
            self,
            "Simulation changes",
            "Save the current experiment before leaving?",
            options.Save | options.Discard | options.Cancel,
            options.Save,
        )
        if reply == options.Save:
            try:
                self.save()
            except (ValueError, OSError, sqlite3.Error) as exc:
                QMessageBox.warning(self, "Save", str(exc))
                return False
        return reply != options.Cancel

    def reject(self):
        if self.confirm():
            super().reject()

    def open_source(self):
        if not self.confirm():
            return
        dlg = OpenCircuit(self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.load(dlg.bench)
        dlg.deleteLater()

    def save(self, fork=False):
        name = self.name.text().strip()
        if fork:
            name, ok = QInputDialog.getText(
                self, "Save a copy", "Name", text=(name + " copy")[:120]
            )
            if not ok:
                return
        self.bench = store.save(self.project, dict(self.bench, name=name), fork=fork)
        self.name.setText(self.bench["name"])
        self.dirty = False
        self.update_header()

    def reset(self):
        self.set_frames(sim.simulate(self.circuit), False)

    def set_frames(self, frames, truth):
        for i, frame in enumerate(frames):
            frame["step"] = i
        self.frames = frames
        self.is_truth = truth
        self.cursor = 0 if truth else len(frames) - 1
        self.populate()
        self.fill_samples()
        self.refresh()

    def advance(self, n):
        prev = [] if self.is_truth else self.frames[: self.cursor + 1]
        seed = prev[-1]["values"] if prev else None
        tick = prev[-1]["tick"] + 1 if prev else 0
        result = sim.simulate(self.circuit, n, initial=seed, start_tick=tick)
        self.set_frames((prev + result)[-256:], False)

    def truth(self):
        inputs = self.circuit["settings"]["inputs"]
        if not inputs:
            raise ValueError("Check Truth input on 1..8 nets and click Apply.")
        self.set_frames(sim.simulate(self.circuit, truth_inputs=inputs), True)
        self.output.setCurrentIndex(1)

    def fill_samples(self):
        probes = self.circuit["settings"]["probes"]
        opts = self.circuit["settings"]
        cols = list(dict.fromkeys((opts["inputs"] if self.is_truth else []) + probes))
        names = [opts["names"].get(k, k) for k in cols]
        self.samples.blockSignals(True)
        self.samples.setColumnCount(len(cols) + 2)
        self.samples.setHorizontalHeaderLabels(
            ["Row" if self.is_truth else "Tick", *names, "Status"]
        )
        rows = [
            [
                i if self.is_truth else f["tick"],
                *[f["values"][k] for k in cols],
                "conflict" if f["conflicts"] else f["status"],
            ]
            for i, f in enumerate(self.frames)
        ]
        fill(self.samples, rows)
        for row, values in enumerate(rows):
            for col, v in enumerate(values[1:-1], 1):
                cell = self.samples.item(row, col)
                cell.setBackground(QColor(draw.LEVEL[v]))
                cell.setForeground(QColor(draw.BG))
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.samples.selectRow(self.cursor)
        self.samples.blockSignals(False)

    def scrub(self, row, *_):
        if not 0 <= row < len(self.frames):
            return
        self.cursor = row
        self.samples.blockSignals(True)
        self.samples.selectRow(row)
        self.samples.blockSignals(False)
        self.refresh()

    def populate(self, *_):
        if self.busy:
            return
        self.busy = True
        c = self.circuit
        s = c["settings"]
        query = self.search.text().strip().casefold()
        keys = [
            k
            for k, n in c["nets"].items()
            if not query
            or query in " ".join([k, s["names"].get(k, ""), *n["terminals"]]).casefold()
        ]
        mos = [
            k
            for k, d in c["devices"].items()
            if not query or query in " ".join([k, d["kind"], *d["pins"].values()]).casefold()
        ]
        self.net_ids = keys[:500]
        self.mos_ids = mos[:500]
        for target, items in ((self.focus_net, self.net_ids), (self.focus_device, self.mos_ids)):
            if (
                target
                and target not in items
                and target in (keys if items is self.net_ids else mos)
            ):
                items[-1] = target

        def roles(k):
            return " / ".join(
                a for valid, a in ((k in s["inputs"], "in"), (k in s["probes"], "probe")) if valid
            )

        fill(
            self.nets,
            [[s["names"].get(k, k), "", s["drives"].get(k, "Z"), roles(k)] for k in self.net_ids],
        )
        fill(
            self.switches,
            [[k, c["devices"][k]["kind"], "", c["devices"][k]["pins"]["G"]] for k in self.mos_ids],
        )
        for grid, items, target in [
            (self.nets, self.net_ids, self.focus_net),
            (self.switches, self.mos_ids, self.focus_device),
        ]:
            if items:
                grid.selectRow(items.index(target) if target in items else 0)
        self.busy = False
        self.selected()
        self.levels()

    def selected(self, *_):
        if self.busy or not self.frames:
            return
        tab = self.tabs.currentIndex()
        s = self.circuit["settings"]
        self.focus_device = self.focus_net = ""
        positions = []
        if tab == 0 and 0 <= self.nets.currentRow() < len(self.net_ids):
            k = self.focus_net = self.net_ids[self.nets.currentRow()]
            n = self.circuit["nets"][k]
            self.alias.setText(s["names"].get(k, ""))
            self.drive.setCurrentText(s["drives"].get(k, "Z"))
            self.input.setChecked(k in s["inputs"])
            self.probe.setChecked(k in s["probes"])
            pins = [
                key + "." + p
                for key, d in self.circuit["devices"].items()
                for p, v in d["pins"].items()
                if v == k
            ]
            text = k + "    ·    " + (", ".join(pins[:12]) or "No switch pin")
            if n["terminals"]:
                text += "\nOriginal   " + ", ".join(n["terminals"][:7])
            if n.get("border"):
                text += "    ·    ROI edge"
            self.net_info.setText(text)
            positions = n["locations"]
        elif tab == 1 and 0 <= self.switches.currentRow() < len(self.mos_ids):
            k = self.focus_device = self.mos_ids[self.switches.currentRow()]
            d = self.circuit["devices"][k]
            self.kind.setCurrentText(d["kind"])
            self.disabled.setChecked(d["disabled"])
            self.mos_info.setText(
                k
                + "   ·   "
                + "    ".join(f"{p} = {d['pins'][p]}" for p in "GAB")
                + ("\nTest wiring" if d.get("edited") else "")
            )
            if d.get("location"):
                positions = [d["location"]]
        elif tab != 2:
            self.net_info.clear()
            self.mos_info.clear()
        self.source_btn.setEnabled(bool(positions) and not self.bench["stale"])
        self.draw()

    def pick(self, kind, key):
        if kind not in ("net", "device"):
            return
        self.focus_net = key if kind == "net" else ""
        self.focus_device = key if kind == "device" else ""
        self.busy = True
        self.search.clear()
        self.tabs.setCurrentIndex(0 if kind == "net" else 1)
        self.busy = False
        self.populate()
        self.levels()

    def fields(self, changes, behavior):
        b = self.bench
        options = sim.update(b["base"], b["settings"], changes)
        prior = self.circuit
        self.circuit = sim.prepare(b["base"], options)
        try:
            if behavior == "reset":
                frames = sim.simulate(self.circuit)
            elif behavior == "advance":
                previous = [] if self.is_truth else self.frames[: self.cursor + 1]
                extra = sim.simulate(
                    self.circuit,
                    initial=previous[-1]["values"] if previous else None,
                    start_tick=previous[-1]["tick"] + 1 if previous else 0,
                )
                frames = (previous + extra)[-256:]
        except ValueError:
            self.circuit = prior
            raise
        b["settings"] = options
        self.edited()
        self.compare_result = None
        self.output.setTabEnabled(2, False)
        if behavior in ("reset", "advance"):
            self.set_frames(frames, False)
        else:
            self.populate()
            self.fill_samples()
            self.refresh()

    def apply_net(self):
        k = self.focus_net
        if not k:
            raise ValueError("Select a net")
        s = self.circuit["settings"]
        patch = dict(
            names={k: self.alias.text().strip() or None}, drives={k: self.drive.currentText()}
        )
        for field, box in [("inputs", self.input), ("probes", self.probe)]:
            if box.isChecked() and k not in s[field]:
                patch[field] = s[field] + [k]
            elif not box.isChecked() and k in s[field]:
                patch[field] = [n for n in s[field] if n != k]
        change = self.drive.currentText() != s["drives"].get(k, "Z")
        self.fields(
            patch,
            "advance" if change else "reset" if self.is_truth and "inputs" in patch else "display",
        )

    def drive_net(self, level):
        if not self.focus_net:
            raise ValueError("Select a net")
        self.fields({"drives": {self.focus_net: level}}, "advance")

    def toggle(self, key=""):
        if key:
            self.pick("net", key)
        if self.focus_net:
            settings = self.circuit["settings"]
            if key and key not in settings["inputs"]:
                self.status.setText(
                    "Check Truth input and click Apply, or use Low / High to drive this net."
                )
                return
            current = self.frames[self.cursor]["values"][self.focus_net]
            self.drive_net("0" if current == "1" else "1")

    def change_topology(self, patch):
        # Remove settings that refer exclusively to a deleted test switch.
        s = self.bench["settings"]
        if "edits" in patch:
            baseline = self.bench["base"]
            updated = dict(s["edits"])
            for k, v in patch["edits"].items():
                if v is None:
                    updated.pop(k, None)
                else:
                    updated[k] = v
            remaining = set(baseline["nets"]) | {
                n for d in updated.values() for n in d["pins"].values()
            }
            devices = set(baseline["devices"]) | set(updated)
            for field in ("inputs", "probes"):
                patch[field] = [n for n in s[field] if n in remaining]
            for field in ("drives", "names"):
                patch[field] = {n: None for n in s[field] if n not in remaining}
            patch["disabled"] = [k for k in patch.get("disabled", s["disabled"]) if k in devices]
            patch["positions"] = {k: None for k in s["positions"] if k not in devices}
        self.fields(patch, "reset")

    def apply_switch(self):
        k = self.focus_device
        if not k:
            raise ValueError("Select a switch")
        disabled = [v for v in self.circuit["settings"]["disabled"] if v != k]
        if self.disabled.isChecked():
            disabled.append(k)
        self.change_topology(dict(types={k: self.kind.currentText()}, disabled=disabled))

    def restore(self):
        k = self.focus_device
        if not k:
            raise ValueError("Select a switch")
        self.change_topology(
            dict(
                edits={k: None},
                types={k: None},
                disabled=[d for d in self.circuit["settings"]["disabled"] if d != k],
            )
        )

    def edit_switch(self, selected):
        if selected and not self.focus_device:
            raise ValueError("Select a switch")
        dlg = EditSwitch(self, self.focus_device if selected else "")
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.pick("device", dlg.key)
        dlg.deleteLater()

    def arrange(self):
        self.bench["settings"]["positions"].clear()
        self.edited()
        self.draw()
        self.fit()

    def drag(self, k, x, y):
        self.bench["settings"]["positions"][k] = [
            max(-100000, min(100000, round(x))),
            max(-100000, min(100000, round(y))),
        ]
        self.edited()
        self.draw()

    def fit(self):
        self.canvas.fit()
        self.wave.fit()

    def draw(self):
        if not self.frames:
            return
        frame = self.frames[self.cursor]
        d = draw.schematic(self.circuit, frame, self.focus_net, self.focus_device)
        self.canvas.show_drawing(d)
        hidden = len(self.circuit["devices"]) - len(d.visible)
        n = len(self.circuit["nets"])
        self.footer.setText(
            (
                "Showing "
                + str(len(d.visible))
                + " switches near selection. Full circuit simulated.   "
                if hidden
                else ""
            )
            + (
                "Use search to reach rows beyond the first 500.   "
                if n > 500 or len(self.circuit["devices"]) > 500
                else ""
            )
            + "0 low   ·   1 high   ·   X unknown   ·   Z floating   ·   Red marks contention"
        )

    def levels(self):
        f = self.frames[self.cursor]
        for i, k in enumerate(self.net_ids):
            value = f["values"][k]
            cell = self.nets.item(i, 1)
            cell.setText(value)
            cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            cell.setBackground(QColor(draw.ALERT if k in f["conflicts"] else draw.LEVEL[value]))
            cell.setForeground(QColor(draw.BG))
            self.nets.item(i, 2).setText(f["drives"].get(k, "Z"))
        for i, k in enumerate(self.mos_ids):
            self.switches.item(i, 2).setText(f["switches"].get(k, "disabled"))

    def refresh(self):
        f = self.frames[self.cursor]
        self.levels()
        self.draw()
        self.wave.show_drawing(draw.waveform(self.circuit, self.frames, selected=self.cursor))
        text = (
            f"Truth row {self.cursor + 1}/{len(self.frames)}"
            if self.is_truth
            else f"Tick {f['tick']}"
        )
        text += f"    ·    {f['status'].upper()} in {f['iterations']} rounds    ·    X {len(f['unknown'])}    ·    Z {len(f['floating'])}    ·    Conflicts {len(f['conflicts'])}    ·    Possible {len(f['possible_conflicts'])}"
        self.status.setText(text)
        messages = list(self.bench["base"]["warnings"])
        unknown = [
            k
            for k, d in self.circuit["devices"].items()
            if d["kind"] == "unknown" and not d["disabled"]
        ]
        if unknown:
            messages.append("Unspecified MOS type   " + ", ".join(unknown))
        for k, d in self.circuit["devices"].items():
            if d["pins"]["A"] == d["pins"]["B"]:
                messages.append(k + " has both banks on the same net.")
        if self.bench["stale"]:
            messages.insert(0, "Saved snapshot   " + self.bench["stale"])
        for key in (
            "conflicts",
            "possible_conflicts",
            "unstable",
            "uncertain",
            "unknown",
            "floating",
        ):
            if f[key]:
                messages.append(key.replace("_", " ").capitalize() + "\n" + ", ".join(f[key]))
        if f["status"] != "stable":
            messages.insert(0, "No stable solution. Affected signals are unknown.")
        self.report.setPlainText(
            "\n\n".join(messages)
            or "No detected conflicts. Verify the physical interpretation independently."
        )
        self.tabs.setTabText(2, "Diagnostics" + (" •" if messages else ""))
        self.status.setStyleSheet(
            "font-weight:600; color:#d25447"
            if f["conflicts"] or f["status"] != "stable"
            else "font-weight:600"
        )

    def inspect(self):
        p = self.project
        b = self.bench
        if self.focus_net:
            points = b["base"]["nets"][self.focus_net]["locations"]
        else:
            points = [b["base"]["devices"][self.focus_device]["location"]]
        dialog = QDialog(self)
        dialog.setWindowTitle("Original source evidence")
        layout = QVBoxLayout(dialog)
        select = QComboBox()
        select.addItems(
            [
                f"{v['label']}    ·    {v['layer']}    ·    {v['xy'][0]:.1f} / {v['xy'][1]:.1f}"
                for v in points
            ]
        )
        layout.addWidget(select)
        row = controls(layout)
        panels = [QLabel(), QLabel()]
        for pane in panels:
            row.addWidget(pane)

        def show(i):
            _, a, z = store.evidence(p, b, self.focus_net, self.focus_device, i)
            for v, img in zip(panels, (a, z)):
                pix = QPixmap()
                pix.loadFromData(png_bytes(img))
                v.setPixmap(pix.scaled(360, 360, Qt.AspectRatioMode.KeepAspectRatio))

        show(0)
        select.currentIndexChanged.connect(show)
        paragraph(layout).setText(
            "Original source location. The red cross marks the original evidence, independent of any test wiring."
        )
        dialog.exec()
        dialog.deleteLater()

    def compare(self):
        recent = store.recent(self.project, limit=100)
        if not recent:
            raise ValueError("Save the other circuit before comparing two experiments")
        s = self.circuit["settings"]
        inputs = s["inputs"]
        outputs = [k for k in s["probes"] if k not in inputs]
        if not outputs or not inputs:
            raise ValueError("Select 1–8 truth inputs and at least one separate output probe")
        dialog = QDialog(self)
        dialog.setWindowTitle("Compare truth tables")
        dialog.resize(540, 275)
        layout = QVBoxLayout(dialog)
        form = QFormLayout()
        layout.addLayout(form)
        other = choice(form, "Saved circuit")
        entries(
            other, [(q["name"] + "  ·  " + q["circuit_id"][:8], q["circuit_id"]) for q in recent]
        )
        version = choice(form, "Revision")

        def update():
            entries(
                version,
                [
                    (str(q["revision"]), q["revision"])
                    for q in store.recent(self.project, other.currentData(), limit=100)
                ],
            )

        other.currentIndexChanged.connect(update)
        update()
        paragraph(layout).setText(
            "Enter corresponding net IDs in the second circuit, in the same order as the current circuit."
        )
        form = QFormLayout()
        layout.addLayout(form)
        target = []
        for title, items in [("Inputs", inputs), ("Outputs", outputs)]:
            line = QLineEdit(", ".join(items))
            form.addRow(title + "    " + ", ".join(items), line)
            target.append(line)

        def compare_now():
            b = store.read(self.project, other.currentData(), version.currentData())
            ids = [[v.strip() for v in q.text().split(",")] for q in target]
            data = runs.compare(self.circuit, store.effective(b), inputs, outputs, *ids)
            self.compare_result = dict(data, second=store.summary(b))
            self.differences.setHorizontalHeaderLabels(
                [
                    ", ".join(inputs),
                    ", ".join(outputs),
                    b["name"] + " r" + str(b["revision"]),
                    "Result",
                ]
            )
            fill(
                self.differences,
                [[v[k] for k in ("inputs", "first", "second", "state")] for v in data["rows"]],
            )
            self.output.setTabEnabled(2, True)
            self.output.setCurrentIndex(2)
            dialog.accept()

        finish(layout, dialog, compare_now, "Compare")
        dialog.exec()
        dialog.deleteLater()

    def export(self):
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export circuit or probe signals",
            "SiliconRE-circuit",
            "Experiment and samples (*.json);;Schematic (*.svg);;Probe samples (*.csv);;Waveforms (*.vcd);;Schematic image (*.png)",
        )
        if not path:
            return
        target = Path(path)
        ext = target.suffix.lower()
        if ext == ".svg":
            target.write_text(draw.svg(self.canvas.drawing), encoding="utf-8")
        elif ext == ".png":
            target.write_bytes(png_bytes(draw.bitmap(self.canvas.drawing, 2400)))
        elif ext == ".csv":
            target.write_text(
                runs.export_csv(self.circuit, self.frames), encoding="utf-8-sig", newline=""
            )
        elif ext == ".vcd":
            target.write_text(runs.vcd(self.circuit, self.frames), encoding="ascii")
        else:
            data = dict(
                self.bench,
                name=self.name.text(),
                unsaved_changes=self.dirty,
                frames=self.frames,
                truth_table=self.is_truth,
                selected=self.cursor,
                comparison=self.compare_result,
                model="Ideal MOS switches, no calibrated delay",
            )
            target.write_text(
                json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8"
            )


def open_circuit(window, bench=None, parent=None):
    dialog = CircuitDialog(window, bench, parent)
    dialog.exec()
    dialog.deleteLater()
