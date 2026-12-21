"""Editable bounding-box candidates, stored in the project SQLite database."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPen, QBrush
from PySide6.QtWidgets import QGraphicsRectItem, QGraphicsItem

try:
    from .project_schema import ensure_trace_schema as ensure_schema
except ImportError:
    from project_schema import ensure_trace_schema as ensure_schema

class CandidateRect(QGraphicsRectItem):
    def __init__(self, row_id, layer, x, y, width, height, status, save_callback):
        super().__init__(0, 0, width, height)
        self.row_id = row_id
        self.layer = layer
        self.status = status
        self.save_callback = save_callback
        self.setPos(x, y)
        self.setZValue(5)
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsMovable |
                      QGraphicsItem.GraphicsItemFlag.ItemIsSelectable |
                      QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.setAcceptHoverEvents(True)
        self.setToolTip(f"Candidate #{row_id}: {status} — drag to correct position")
        self.refresh_style()

    def refresh_style(self):
        colors = {"candidate": "#00e5ff", "accepted": "#00dd66", "rejected": "#ff5555"}
        self.setPen(QPen(QColor(colors[self.status]), 2))
        self.setBrush(QBrush(QColor(0, 0, 0, 0)))

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        self.save_callback(self)

    def set_status(self, status):
        self.status = status
        self.refresh_style()
        self.setToolTip(f"Candidate #{self.row_id}: {status}")
        self.save_callback(self)
