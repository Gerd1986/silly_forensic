"""Zoomable vector view shared by the switch schematic and waveform inspector."""

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget, QSizePolicy, QToolTip
import circuit_drawing as draw


class Canvas(QWidget):
    picked = Signal(str, str)
    toggled = Signal(str)
    moved = Signal(str, float, float)

    def __init__(self, wave=False):
        super().__init__()
        self.wave = wave
        self.setMinimumSize(290, 85 if wave else 186)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.auto = True
        self.drawing = None
        self.origin = QPointF()
        self.scale = 1.0
        self.drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def show_drawing(self, drawing, reset=False):
        self.drawing = drawing
        if reset or self.auto:
            self.fit()
        self.update()

    def fit(self):
        self.auto = True
        if self.drawing:
            w, h = self.drawing.size
            self.scale = min(2.0, (self.width() - 12) / w, (self.height() - 12) / h)
            self.origin = QPointF(
                (self.width() - w * self.scale) / 2, (self.height() - h * self.scale) / 2
            )
        self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.auto:
            self.fit()

    def coord(self, pos):
        return (pos - self.origin) / self.scale

    def hit(self, pos):
        p = self.coord(pos)
        return self.drawing.hit(p.x(), p.y()) if self.drawing else ("", "")

    def wheelEvent(self, event):
        p = event.position()
        center = self.coord(p)
        self.auto = False
        self.scale = min(
            7.0, max(0.05, self.scale * (1.18 if event.angleDelta().y() > 0 else 1 / 1.18))
        )
        self.origin = p - center * self.scale
        self.update()
        event.accept()

    def mousePressEvent(self, event):
        p = event.position()
        kind, key = self.hit(p)
        if event.button() == Qt.MouseButton.MiddleButton:
            kind = key = ""
        if event.button() == Qt.MouseButton.RightButton:
            self.fit()
            return
        anchor = QPointF(*self.drawing.positions[key]) if kind == "device" else None
        self.drag = kind, key, p, self.origin, anchor
        self.setCursor(Qt.CursorShape.ClosedHandCursor)
        if kind == "frame":
            self.picked.emit(kind, key)

    def mouseMoveEvent(self, event):
        p = event.position()
        if self.drag is None:
            kind, key = self.hit(p)
            self.setCursor(
                Qt.CursorShape.PointingHandCursor if key else Qt.CursorShape.OpenHandCursor
            )
            if key and kind != "frame":
                QToolTip.showText(
                    event.globalPosition().toPoint(),
                    f"{key}   ·   "
                    + ("Drag to move" if kind == "device" else "Double-click an input to toggle"),
                    self,
                )
            return
        kind, key, start, origin, anchor = self.drag
        delta = p - start
        if delta.manhattanLength() < 3:
            return
        if kind == "device":
            pt = anchor + delta / self.scale
            self.moved.emit(key, pt.x(), pt.y())
        elif kind == "frame" and event.buttons() & Qt.MouseButton.LeftButton:
            target, i = self.hit(p)
            if target == "frame":
                self.picked.emit(target, i)
        else:
            self.auto = False
            self.origin = origin + delta
            self.update()

    def mouseReleaseEvent(self, event):
        old = self.drag
        self.drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        if old is not None:
            kind, key, p, _, _ = old
            if (event.position() - p).manhattanLength() < 3 and kind != "frame":
                self.picked.emit(kind, key)

    def mouseDoubleClickEvent(self, event):
        kind, key = self.hit(event.position())
        if kind == "net":
            self.toggled.emit(key)
        elif not key:
            self.fit()

    def paintEvent(self, event):
        painter = QPainter(self)
        try:
            painter.fillRect(self.rect(), QColor(draw.BG))
            if not self.drawing:
                return
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.translate(self.origin)
            painter.scale(self.scale, self.scale)
            for kind, c, *args in self.drawing.commands:
                if kind == "line":
                    color, width, dashed = args
                    pen = QPen(QColor(color), width)
                    if dashed:
                        pen.setDashPattern([2, 1.5])
                    painter.setPen(pen)
                    painter.drawLine(QPointF(*c[:2]), QPointF(*c[2:]))
                elif kind == "text":
                    text, color, size, bold = args
                    font = QFont(self.font())
                    font.setPixelSize(size)
                    font.setBold(bold)
                    painter.setFont(font)
                    painter.setPen(QColor(color))
                    painter.drawText(QPointF(c[0], c[1] + size), text)
                else:
                    fill, border = args[:2]
                    painter.setBrush(QColor(fill))
                    painter.setPen(QPen(QColor(border), 1.25) if border else Qt.PenStyle.NoPen)
                    if kind == "dot":
                        painter.drawEllipse(QPointF(*c[:2]), c[2], c[2])
                    else:
                        painter.drawRoundedRect(QRectF(*c), args[2], args[2])
        finally:
            painter.end()
