"""Local training and optical evidence details for the Active scanner."""

from PySide6.QtCore import QThread, Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

import active_models


def model_details(info):
    if not info or not info.get("available", True):
        return "No trained model for this project."
    lines = ["Source  " + str(info.get("source", "project"))]
    counts = info.get("counts") or {}
    if counts:
        lines.append(
            f"{counts.get('positive', 0)} positive  ·  {counts.get('negative', 0)} negative"
            f"  ·  {counts.get('groups', 0)} groups"
        )
    val = info.get("validation") or {}
    metric = val.get("balanced_accuracy")
    if metric is None:
        lines.append("Grouped validation unavailable.")
    else:
        lines.append(
            f"Grouped validation  {val.get('tested', 0)} held out  ·  {val.get('folds', 0)} folds\n"
            f"Balanced accuracy on supplied labels  {metric:.1%}"
        )
    if info.get("revision"):
        lines.append(f"Revision  {info['revision']}")
    if info.get("guidance"):
        lines.append(str(info["guidance"]))
    return "\n".join(lines)


def optical_scores(item):
    lines = []
    if item.get("confidence") is not None:
        lines.append(f"Optical confidence  {item['confidence']:.0%}")
    if item.get("ml_score") is not None:
        lines.append(f"Local model support  {item['ml_score']:.0%}")
    match = item.get("similarity")
    if match:
        lines.append(
            f"Closest match  {match['id']}  ·  {match['orientation']}  ·  {match['score']:.3f}"
        )
    if item.get("finger_group"):
        lines.append(f"Finger group  {item['finger_group']}")
    return lines


class TrainingThread(QThread):
    """Only plain input values cross the thread boundary. Read results after finished."""

    def __init__(self, parent, project, source, path):
        super().__init__(parent)
        self.project, self.source, self.path = project, source, path
        self.error = None
        self.summary = None

    def run(self):
        try:
            if self.source == 0:
                self.summary = active_models.train_reviews(self.project)
            elif self.source == 1:
                self.summary = active_models.train_file(self.project, self.path)
            else:
                self.summary = active_models.train_catalog(self.project, self.path)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class TrainingDialog(QDialog):
    def __init__(self, parent, project):
        super().__init__(parent)
        self.setWindowTitle("Local model · Active scanner")
        self.resize(550, 525)
        self.project = project
        self.worker = None
        layout = QVBoxLayout(self)
        group = QGroupBox("Current project model")
        layout.addWidget(group, 1)
        box = QVBoxLayout(group)
        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        box.addWidget(self.summary)
        self.sources = QGroupBox("Training examples")
        layout.addWidget(self.sources)
        sources = QVBoxLayout(self.sources)
        self.source = QComboBox()
        self.source.addItems(
            ["Reviewed transistor candidates", "Labeled regions · CSV or JSON", "Standard cells · Katalog.json"]
        )
        sources.addWidget(self.source)
        self.file_row = QWidget()
        row = QHBoxLayout(self.file_row)
        row.setContentsMargins(0, 0, 0, 0)
        self.path = QLineEdit()
        self.browse = QPushButton("Browse…")
        self.browse.clicked.connect(self.choose_file)
        row.addWidget(self.path, 1)
        row.addWidget(self.browse)
        sources.addWidget(self.file_row)
        self.help = QLabel()
        self.help.setWordWrap(True)
        self.help.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        sources.addWidget(self.help)
        caution = QLabel(
            "Training saves a model revision in this project. Scores depend on the training "
            "labels and cannot establish electrical function. "
            "Select Use local model for a new scan to apply it."
        )
        caution.setWordWrap(True)
        layout.addWidget(caution)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.message)
        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        self.refresh = QPushButton("Refresh status")
        self.train = QPushButton("Train and save")
        self.close_btn = QPushButton("Close")
        for btn, action in (
            (self.refresh, self.update_summary),
            (self.train, self.start_training),
            (self.close_btn, self.reject),
        ):
            btn.setAutoDefault(False)
            btn.clicked.connect(action)
            buttons.addWidget(btn)
        self.source.currentIndexChanged.connect(self.change_source)
        self.change_source()
        self.update_summary()

    def update_summary(self):
        try:
            self.summary.setPlainText(model_details(active_models.status(self.project)))
            self.message.clear()
        except Exception as exc:
            self.summary.clear()
            self.message.setText(f"Could not load the model. {exc}")

    def change_source(self):
        method = self.source.currentIndex()
        self.path.clear()
        self.file_row.setVisible(method > 0)
        self.help.setText(
            [
                "Use explicit confirmed and rejected transistor reviews. Include both classes "
                "from multiple image regions for grouped validation.",
                "Fields  x, y, width, height, layer, label, group, axis. "
                "Use 1 or 0 for the label. Keep related examples in the same group.",
                "Select Katalog.json beside Referenzen.zip. The catalog uses provisional "
                "standard-cell labels and comparison positions. Validate against manual examples.",
            ][method]
        )
        self.message.clear()

    def choose_file(self):
        kind = "Katalog.json (Katalog.json)" if self.source.currentIndex() == 2 else "Examples (*.csv *.json)"
        path, _ = QFileDialog.getOpenFileName(self, "Select training data", "", kind)
        if path:
            self.path.setText(path)

    def set_busy(self, busy):
        for widget in (self.sources, self.train, self.close_btn, self.refresh):
            widget.setEnabled(not busy)
        self.progress.setVisible(busy)

    def start_training(self):
        if self.worker is not None:
            return
        source, path = self.source.currentIndex(), self.path.text().strip()
        if source and not path:
            self.message.setText("Select a training file first.")
            return
        self.set_busy(True)
        self.message.setText("Training locally. Please leave this dialog open.")
        self.worker = TrainingThread(self, self.project, source, path)
        self.worker.finished.connect(self.finished_training)
        self.worker.start()

    def finished_training(self):
        worker = self.worker
        self.worker = None
        self.set_busy(False)
        if worker.error is not None:
            self.message.setText(f"Training failed. {worker.error}")
        else:
            self.summary.setPlainText(model_details(worker.summary))
            self.message.setText("Model saved. Existing scan results are unchanged.")
        worker.deleteLater()

    def closeEvent(self, event):
        if self.worker is not None:
            event.ignore()
        else:
            super().closeEvent(event)

    def done(self, result):
        if self.worker is None:
            super().done(result)

