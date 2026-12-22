"""Visionneuse : zoom, déplacement, étirement d'affichage, comparaison avant/après."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from ..process import autostretch_params, mtf


def render8(data, stf=None):
    """(C, H, W) float -> QImage. stf : [(noirs, demi-tons)] ou None.

    N'utilise que NumPy : appelé depuis le thread de l'interface.
    """
    C, H, W = data.shape
    x = np.linspace(0, 1, 65536)
    out = np.empty((H, W, 3), np.uint8)
    for c in range(3):
        if c < C:
            c0, m = stf[c] if stf else (0.0, 0.5)
            lut = (mtf(np.clip((x - c0) / (1 - c0), 0, 1), m) * 255 + 0.5).astype(np.uint8)
            idx = np.clip(np.nan_to_num(data[c]), 0, 1) * 65535
            out[..., c] = lut[idx.astype(np.uint16)]
        else:
            out[..., c] = out[..., 0]
    return QImage(out.data, W, H, 3 * W, QImage.Format.Format_RGB888).copy()


class Viewer(QWidget):
    hovered = Signal(str)
    cropped = Signal(float, float, float, float)      # x, y, l, h en %
    LEVELS = 5

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setMinimumSize(360, 300)
        self.img = self.before = None
        self.stretch = True
        self.scale, self.pos = 1.0, QPointF(0, 0)
        self._fit = True
        self._pyr = {}
        self._drag = self._sel = None
        self.split = None                     # position 0..1 du volet avant/après
        self.hint = ""

    # ── Contenu ──
    def set_image(self, img, before=None):
        same = self.img is not None and img is not None and img.shape[1:] == self.img.shape[1:]
        self.img = img
        self.before = before if before is not None and img is not None and before.shape[1:] == img.shape[1:] else None
        self._pyr = {}
        self._sel = None
        if not same:
            self._fit = True
        self.update()

    def set_stretch(self, on):
        self.stretch = on
        self._pyr = {}
        self.update()

    def set_split(self, on):
        self.split = 0.5 if on else None
        self.update()

    def _qimage(self, which, level):
        key = which, level
        if key not in self._pyr:
            img = self.img if which == 0 else self.before
            skey = which, "stf"
            if skey not in self._pyr:
                self._pyr[skey] = autostretch_params(img.data, linked=False) if self.stretch and img.meta.get("linear") else None
            n = 2 ** level
            d = img.data
            if n > 1:
                C, H, W = d.shape
                H2, W2 = H // n, W // n
                # Moyenne de quelques échantillons par bloc : rapide et sans moiré
                off = [0] if n == 1 else [0, n // 2]
                d = sum(d[:, a:H2 * n:n, b:W2 * n:n] for a in off for b in off) / len(off) ** 2
            self._pyr[key] = render8(d, self._pyr[skey])
        return self._pyr[key]

    # ── Géométrie ──
    def fit(self):
        self._fit = True
        self.update()

    def zoom_to(self, s, at=None):
        if self.img is None:
            return
        at = at or QPointF(self.width() / 2, self.height() / 2)
        s = min(max(s, 0.02), 32)
        self.pos = at - (at - self.pos) * (s / self.scale)
        self.scale, self._fit = s, False
        self.update()

    def _layout(self):
        _, H, W = self.img.shape
        if self._fit:
            self.scale = min(self.width() / W, self.height() / H) * 0.98
            self.pos = QPointF((self.width() - W * self.scale) / 2, (self.height() - H * self.scale) / 2)

    def _to_img(self, p):
        return (p.x() - self.pos.x()) / self.scale, (p.y() - self.pos.y()) / self.scale

    # ── Dessin ──
    def paintEvent(self, _):
        g = QPainter(self)
        g.fillRect(self.rect(), QColor("#0b0d12"))
        if self.img is None:
            g.setPen(QColor("#8a93a6"))
            g.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.hint)
            return
        self._layout()
        _, H, W = self.img.shape
        level = int(np.clip(np.floor(np.log2(max(1 / self.scale, 1))), 0, self.LEVELS))
        g.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.scale < 3)
        rect = QRectF(self.pos.x(), self.pos.y(), W * self.scale, H * self.scale)
        g.drawImage(rect, self._qimage(0, level))
        if self.split is not None and self.before is not None:
            x = self.split * self.width()
            g.save()
            g.setClipRect(QRectF(0, 0, x, self.height()))
            g.drawImage(rect, self._qimage(1, level))
            g.restore()
            g.setPen(QPen(QColor("#7cc4ff"), 2))
            g.drawLine(QPointF(x, 0), QPointF(x, self.height()))
            g.drawText(QPointF(max(x - 48, 4), 20), "Avant")
            g.drawText(QPointF(x + 8, 20), "Après")
        if self._sel:
            a, b = self._sel
            g.setPen(QPen(QColor("#ffd479"), 1.5, Qt.PenStyle.DashLine))
            g.drawRect(QRectF(a, b).normalized())

    # ── Souris ──
    def wheelEvent(self, e):
        self.zoom_to(self.scale * 1.0015 ** e.angleDelta().y(), e.position())

    def mousePressEvent(self, e):
        p = e.position()
        if self.img is None:
            return
        if e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self._sel = [p, p]
        elif self.split is not None and abs(p.x() - self.split * self.width()) < 10:
            self._drag = "split"
        else:
            self._drag = p - self.pos

    def mouseMoveEvent(self, e):
        p = e.position()
        if self.img is None:
            return
        if self._sel and e.buttons():
            self._sel[1] = p
            self.update()
        elif self._drag == "split":
            self.split = min(max(p.x() / self.width(), 0.02), 0.98)
            self.update()
        elif self._drag is not None:
            self.pos, self._fit = p - self._drag, False
            self.update()
        x, y = (int(np.floor(v)) for v in self._to_img(p))
        _, H, W = self.img.shape
        self.hovered.emit(f"x {x}  y {y}   " + "  ".join(f"{v:.4f}" for v in self.img.data[:, y, x])
                          if 0 <= x < W and 0 <= y < H else "")

    def mouseReleaseEvent(self, _):
        if self._sel:
            (x0, y0), (x1, y1) = (self._to_img(q) for q in self._sel)
            _, H, W = self.img.shape
            x0, x1 = sorted(min(max(v / W, 0), 1) * 100 for v in (x0, x1))
            y0, y1 = sorted(min(max(v / H, 0), 1) * 100 for v in (y0, y1))
            if x1 - x0 > 1 and y1 - y0 > 1:
                self.cropped.emit(x0, y0, x1 - x0, y1 - y0)
            else:
                self._sel = None
                self.update()
        self._drag = None

    def mouseDoubleClickEvent(self, e):
        self.fit() if not self._fit else self.zoom_to(1.0, e.position())


class Histogram(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(76)
        self.h = None

    def set_image(self, img):
        if img is None:
            self.h = None
        else:
            st = max(1, int((img.data[0].size / 5e5) ** 0.5))
            hs = []
            for c in img.data:
                v = c[::st, ::st]
                hs.append(np.histogram(v[np.isfinite(v)], 256, (0, 1))[0])
            self.h = np.sqrt(np.array(hs, float))
            self.h[:, [0, -1]] = np.minimum(self.h[:, [0, -1]], self.h[:, 1:-1].max(1, keepdims=True))
        self.update()

    def paintEvent(self, _):
        g = QPainter(self)
        g.setRenderHint(QPainter.RenderHint.Antialiasing)
        g.fillRect(self.rect(), QColor("#0b0d12"))
        if self.h is None:
            return
        W, H, top = self.width(), self.height(), max(self.h.max(), 1e-9)
        cols = ["#ff6b6b", "#6bdc8c", "#6ba8ff"] if len(self.h) == 3 else ["#d5dbe8"]
        for h, col in zip(self.h, cols):
            p = QPainterPath(QPointF(0, H))
            for i, v in enumerate(h):
                p.lineTo(i / 255 * W, H - v / top * (H - 6))
            p.lineTo(W, H)
            c = QColor(col)
            g.setPen(QPen(c, 1.2))
            c.setAlpha(45)
            g.setBrush(c)
            g.drawPath(p)
