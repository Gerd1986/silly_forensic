"""Source selection and local MOS connectivity editing."""

from PySide6.QtWidgets import QCheckBox, QComboBox, QDialog, QFormLayout, QLineEdit, QVBoxLayout
import analysis_jobs as jobs
from analysis_job_ui import number
from net_ui import entries, paragraph
import net_variants
from stack_ui import controls, button
import circuit_store as store
import switch_sim as sim


def finish(layout, dialog, action, title="Open"):
    row = controls(layout)
    row.addStretch()
    button(row, "Cancel", dialog.reject)
    button(row, title, action).setDefault(True)


def choice(form, title, options=(), value=None, editable=False):
    box = QComboBox()
    box.setEditable(editable)
    box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    box.setMinimumContentsLength(12)
    box.setMaxVisibleItems(20)
    entries(box, [(str(o), o) for o in options], value)
    form.addRow(title, box)
    return box


class OpenCircuit(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.project = parent.project
        self.setWindowTitle("Choose circuit source")
        self.resize(575, 282)
        self.bench = None
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        self.kind = choice(form, "Source")
        self.item = choice(form, "Selection")
        self.rev = choice(form, "Revision / variant")
        self.index = number(1, 256, 1)
        form.addRow("Active region", self.index)
        self.reviewed = QCheckBox("Only contacts reviewed and accepted in this run")
        form.addRow("", self.reviewed)
        self.info = paragraph(layout)
        layout.addStretch()
        self.saved = store.recent(self.project, limit=100)
        self.studies = net_variants.recent(self.project, 100)
        self.scans = {
            kind: [q for q in jobs.recent(self.project, 100, kind) if q["status"] == "completed"]
            for kind in ("active", "multilayer")
        }
        entries(
            self.kind,
            [
                ("Saved circuits", "saved"),
                ("Multilayer nets", "multilayer"),
                ("Net variant", "variant"),
                ("Active scan", "active"),
                ("Annotated MOS transistors", "manual"),
                ("Examples", "example"),
            ],
            "saved"
            if self.saved
            else "multilayer"
            if self.scans["multilayer"]
            else "variant"
            if self.studies
            else "active"
            if self.scans["active"]
            else "example",
        )
        self.kind.currentIndexChanged.connect(self.configure)
        self.item.currentIndexChanged.connect(self.detail)
        self.configure()
        finish(layout, self, self.open_source)

    def configure(self, *_):
        k = self.kind.currentData()
        if k == "saved":
            options = [
                (f"{v['name']}   ·   {v['circuit_id'][:8]}", v["circuit_id"]) for v in self.saved
            ]
        elif k == "variant":
            options = [
                (v["name"] + "   ·   " + v["study_id"][:8], v["study_id"]) for v in self.studies
            ]
        elif k in self.scans:
            options = [
                (
                    v.get("layer", v.get("reference", ""))
                    + "   ·   "
                    + v["job_id"][:8]
                    + "   ·   "
                    + v["created_at"][:16],
                    v["job_id"],
                )
                for v in self.scans[k]
            ]
        elif k == "example":
            options = [(v, key) for key, v in store.EXAMPLES.items()]
        else:
            options = [("Manual MOS devices and accepted connections", "manual")]
        entries(self.item, options)
        self.reviewed.setEnabled(k == "multilayer")
        self.index.setEnabled(k == "active")
        self.rev.setEnabled(k in ("saved", "variant"))
        self.info.setText(
            "Simulation settings and switch edits are kept separate from source evidence."
            if options
            else "No entries of this type. Choose another source."
        )
        self.detail()

    def detail(self, *_):
        k = self.kind.currentData()
        key = self.item.currentData()
        choices = []
        if key and k == "saved":
            choices = [
                (f"r{v['revision']}   ·   {v['at'][:16]}   ·   {v['actor']}", v["revision"])
                for v in store.recent(self.project, key, limit=100)
            ]
        elif key and k == "variant":
            data = next(v for v in self.studies if v["study_id"] == key)
            choices = [(f"{v['name']}   ·   r{v['revision']}", v["id"]) for v in data["variants"]]
        elif key and k == "active":
            self.index.setMaximum(next(v["done"] for v in self.scans[k] if v["job_id"] == key))
        entries(self.rev, choices)

    def open_source(self):
        kind = self.kind.currentData()
        key = self.item.currentData()
        if not key:
            raise ValueError("Select an available source")
        if kind == "saved":
            self.bench = store.read(self.project, key, self.rev.currentData())
        elif kind == "variant":
            self.bench = store.from_variant(self.project, key, self.rev.currentData())
        elif kind == "manual":
            self.bench = store.manual(self.project)
        elif kind == "example":
            self.bench = store.example(key)
        else:
            self.bench = store.from_job(
                self.project,
                key,
                self.index.value() - 1 if kind == "active" else 0,
                kind == "multilayer" and self.reviewed.isChecked(),
            )
        self.accept()


class EditSwitch(QDialog):
    def __init__(self, parent, key=""):
        super().__init__(parent)
        self.setWindowTitle("Edit test switch" if key else "Add test switch")
        self.resize(430, 300)
        self.editor = parent
        self.original = key
        self.changes = None
        self.key = key
        circuit = parent.circuit
        device = circuit["devices"].get(key, {})
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        self.ident = QLineEdit(key)
        self.ident.setReadOnly(bool(key))
        form.addRow("Switch ID", self.ident)
        self.kind = choice(form, "Type", sim.KINDS, device.get("kind"))
        self.pins = {}
        for p, title in [("G", "Gate"), ("A", "Bank A"), ("B", "Bank B")]:
            box = choice(form, title, list(circuit["nets"]), device.get("pins", {}).get(p), True)
            if not key:
                box.setEditText("")
            self.pins[p] = box
        paragraph(layout).setText(
            "Choose net IDs or enter new ones. A/B are interchangeable. Changes affect this experiment only."
        )
        finish(layout, self, self.apply, "Apply")

    def apply(self):
        key = self.ident.text().strip()
        if not self.original and key in self.editor.circuit["devices"]:
            raise ValueError("Use a new switch ID")
        pins = {p: b.currentText().strip() for p, b in self.pins.items()}
        edit = dict(kind=self.kind.currentText(), pins=pins)
        changes = dict(edits={key: edit}, types={key: None})
        self.editor.change_topology(changes)
        self.key = key
        self.accept()
