"""Programmatically drawn shield icons (no external asset dependency)."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QIcon,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)

from ..controller import StatusSnapshot

_STATE_COLORS = {
    "protected": QColor("#1f7a5a"),
    "dev": QColor("#b45309"),
    "warning": QColor("#d97706"),
    "paused": QColor("#475569"),
    "unavailable": QColor("#b91c1c"),
    "disabled": QColor("#6b7280"),
}

_ICON_CACHE: dict[tuple[str, int], QIcon] = {}


def select_icon_state(snapshot: StatusSnapshot) -> str:
    if snapshot.clipboard_error:
        return "unavailable"
    if snapshot.has_warning:
        return "warning"
    if not snapshot.protection_enabled:
        return "disabled"
    if snapshot.paused:
        return "paused"
    status = snapshot.ai_state.status
    if status in {"unavailable", "blocked_remote"}:
        return "unavailable"
    if status == "dev":
        return "dev"
    if status == "loading":
        return "paused"
    return "protected"


def _shield_path(rect: QRectF) -> QPainterPath:
    left, top = rect.left(), rect.top()
    width, height = rect.width(), rect.height()
    cx = rect.center().x()
    right = rect.right()
    bottom = rect.bottom()
    path = QPainterPath()
    path.moveTo(cx, top)
    path.lineTo(right, top + height * 0.18)
    path.lineTo(right, top + height * 0.52)
    path.cubicTo(
        right,
        top + height * 0.76,
        cx + width * 0.16,
        top + height * 0.9,
        cx,
        bottom,
    )
    path.cubicTo(
        cx - width * 0.16,
        top + height * 0.9,
        left,
        top + height * 0.76,
        left,
        top + height * 0.52,
    )
    path.lineTo(left, top + height * 0.18)
    path.closeSubpath()
    return path


def _draw_symbol(painter: QPainter, state: str, rect: QRectF) -> None:
    cx = rect.center().x()
    cy = rect.top() + rect.height() * 0.48
    white = QColor("#ffffff")
    pen = QPen(white, max(1.5, rect.width() * 0.055), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    if state in {"protected", "dev"}:
        if state == "protected":
            path = QPainterPath()
            path.moveTo(cx - rect.width() * 0.16, cy)
            path.lineTo(cx - rect.width() * 0.04, cy + rect.height() * 0.12)
            path.lineTo(cx + rect.width() * 0.18, cy - rect.height() * 0.12)
            painter.drawPath(path)
        else:
            font = QFont("Sans")
            font.setBold(True)
            font.setPixelSize(max(8, int(rect.height() * 0.2)))
            painter.setFont(font)
            painter.drawText(
                QRectF(rect.left(), cy - rect.height() * 0.16, rect.width(), rect.height() * 0.34),
                Qt.AlignmentFlag.AlignCenter,
                "DEV",
            )
    elif state == "warning":
        painter.drawLine(QPointF(cx, cy - rect.height() * 0.15), QPointF(cx, cy + rect.height() * 0.04))
        painter.setBrush(QBrush(white))
        painter.drawEllipse(QPointF(cx, cy + rect.height() * 0.16), rect.width() * 0.04, rect.width() * 0.04)
    elif state == "paused":
        bar_w = rect.width() * 0.08
        bar_h = rect.height() * 0.22
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(white))
        painter.drawRoundedRect(QRectF(cx - bar_w * 1.4, cy - bar_h / 2, bar_w, bar_h), 2, 2)
        painter.drawRoundedRect(QRectF(cx + bar_w * 0.4, cy - bar_h / 2, bar_w, bar_h), 2, 2)
    elif state == "unavailable":
        length = rect.width() * 0.12
        painter.drawLine(QPointF(cx - length, cy - length), QPointF(cx + length, cy + length))
        painter.drawLine(QPointF(cx - length, cy + length), QPointF(cx + length, cy - length))
    elif state == "disabled":
        painter.drawLine(QPointF(cx - rect.width() * 0.14, cy), QPointF(cx + rect.width() * 0.14, cy))


def state_icon(state: str, size: int = 64) -> QIcon:
    key = (state, size)
    cached = _ICON_CACHE.get(key)
    if cached is not None:
        return cached
    icon = QIcon()
    for scale in (1, 2):
        pixel_size = size * scale
        pixmap = QPixmap(pixel_size, pixel_size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        margin = pixel_size * 0.1
        rect = QRectF(margin, margin, pixel_size - 2 * margin, pixel_size - 2 * margin)
        path = _shield_path(rect)
        color = _STATE_COLORS.get(state, _STATE_COLORS["protected"])
        painter.setPen(QPen(color.darker(130), max(1.0, pixel_size * 0.025)))
        painter.setBrush(QBrush(color))
        painter.drawPath(path)
        _draw_symbol(painter, state, rect)
        painter.end()
        icon.addPixmap(pixmap)
    _ICON_CACHE[key] = icon
    return icon


def app_icon() -> QIcon:
    return state_icon("protected", 128)
