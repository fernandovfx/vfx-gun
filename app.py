"""VFX Gun — Muzzle Flash & Ballistic VFX Compositor (app desktop, PySide6).

Uso: python app.py   (ou run_vfxgun.bat)

No vídeo (arma 3D guia, só mouse):
  esquerdo fora da arma / no ponto da boca ... posição (cria o disparo no quadro atual)
  esquerdo arrastando sobre a arma ........... gira livre em 3D (trackball)
  direito arrastando ......................... gira no eixo da câmera · direito sem arrastar / Delete: apaga
  roda do mouse .............................. escala da arma · Shift+arrastar: mira 2D
  ← →  quadro a quadro · Espaço  play/pausa
"""
import math
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QPointF, QRectF, QTimer
from PySide6.QtGui import QImage, QPainter, QPen, QColor, QKeySequence, QShortcut, QPolygonF
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QLabel, QSlider,
                               QPushButton, QComboBox, QCheckBox, QScrollArea, QFormLayout, QGroupBox, QFileDialog,
                               QInputDialog, QMessageBox, QProgressDialog, QDoubleSpinBox, QLineEdit, QColorDialog)

from vfx_gun import elements
from vfx_gun.exporter import Source, export_composite, export_alpha_pass
from vfx_gun.model import (PARAMS, PARAM_GROUPS, CHOICES, AMBIENTS, WEAPON_PRESETS, AMBIENT_ENV_KEYS,
                           AMBIENT_LOOK_SCALE, GUNS, Project, Shot, aim_from_drag, gun_mesh, gun_faces, gun_rot,
                           euler_from_rot, axis_rot)
from vfx_gun.renderer import Renderer
from vfx_gun.fit import fit_points, solve_pose
from vfx_gun.track import SamTracker, SAM_PROMPTS, track_points
from vfx_gun.depth import DepthEngine, DepthCache, preview as depth_preview

class NoWheelSlider(QSlider):
    """A roda do mouse rola o painel, não muda o valor sem querer."""
    def wheelEvent(self, e):
        e.ignore()


class NoWheelCombo(QComboBox):
    def wheelEvent(self, e):
        e.ignore()


class NoWheelSpin(QDoubleSpinBox):
    def wheelEvent(self, e):
        e.ignore()


class ProfileEditor(QWidget):
    """Editor da curva livre da pluma: 6 pontos (da boca à ponta), arrastar sobe/desce a largura."""
    changed = Signal(list)

    def __init__(self, pts):
        super().__init__()
        self.pts = list(pts)
        self.setFixedHeight(84)
        self._drag = None

    def set_points(self, pts):
        self.pts = list(pts)
        self.update()

    def _xy(self, i):
        w, h = self.width() - 16, self.height() - 16
        return 8 + w * i / (len(self.pts) - 1), 8 + h * (1 - self.pts[i] / 1.2)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(24, 24, 28))
        mid = self.height() - 8
        poly = [QPointF(8, mid)] + [QPointF(*self._xy(i)) for i in range(len(self.pts))] + [QPointF(self.width() - 8, mid)]
        p.setBrush(QColor(255, 170, 60, 70))
        p.setPen(QPen(QColor(255, 190, 90), 1.5))
        p.drawPolygon(QPolygonF(poly))
        p.setBrush(QColor(255, 230, 150))
        for i in range(len(self.pts)):
            p.drawEllipse(QPointF(*self._xy(i)), 4, 4)
        p.setPen(QColor(140, 140, 150))
        p.drawText(10, 16, "boca")
        p.drawText(self.width() - 40, 16, "ponta")

    def mousePressEvent(self, e):
        d = [abs(self._xy(i)[0] - e.position().x()) for i in range(len(self.pts))]
        self._drag = int(np.argmin(d))
        self.mouseMoveEvent(e)

    def mouseMoveEvent(self, e):
        if self._drag is None:
            return
        h = self.height() - 16
        v = (1 - (e.position().y() - 8) / h) * 1.2
        self.pts[self._drag] = round(float(min(1.2, max(0.05, v))), 3)
        self.update()

    def mouseReleaseEvent(self, _):
        if self._drag is not None:
            self._drag = None
            self.changed.emit(list(self.pts))


PREVIEW_MAX_W = 1100          # a prévia trabalha numa cópia reduzida (rápida); a exportação é em resolução cheia


def scaled_project(prj, f):
    """Cópia do projeto com coordenadas/escala multiplicadas por f (para a prévia reduzida)."""
    p = Project(dict(prj.params), [replace(s, x=s.x * f, y=s.y * f, sc=s.sc * f) for s in prj.shots])
    return p


def to_qimage(rgb):
    a = np.ascontiguousarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    h, w, _ = a.shape
    return QImage(a.data, w, h, 3 * w, QImage.Format_RGB888).copy()


# ---- visor ------------------------------------------------------------------------------------------
class Viewer(QWidget):
    """Visor com a arma 3D guia, manipulada só com o mouse (sem gizmo na tela):
      * botão esquerdo no ponto da boca ou fora da arma ... mover (clicar fora põe a boca ali / cria o disparo)
      * botão esquerdo sobre a arma ....................... girar livre em 3D (trackball)
      * botão direito arrastando .......................... girar no eixo da câmera (giro na tela)
      * botão direito sem arrastar / Delete ............... apaga o disparo do quadro
      * roda do mouse ..................................... escala da arma
      * Shift+arrastar = mira 2D · Ctrl+arrastar = trackball em qualquer lugar
    Enquanto arrasta, só o wireframe redesenha (fluido); o efeito é recalculado quando o mouse para."""
    edited = Signal()          # edição terminada ou pausa: recalcula o efeito
    moving = Signal()          # durante o arraste: só redesenha a guia e os campos

    HANDLE = 7

    def __init__(self, win):
        super().__init__()
        self.win, self.img = win, None
        self.setMinimumSize(640, 360)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.drag, self.hover = None, None
        self.fit = None            # modo encaixe por pontos: lista de cliques (coordenadas do quadro)

    def set_image(self, qimg):
        self.img = qimg
        self.update()

    def _rect(self):
        if not self.img:
            return 0, 0, 1
        W, H = self.win.src.W, self.win.src.H
        s = min(self.width() / W, self.height() / H)
        return (self.width() - W * s) / 2, (self.height() - H * s) / 2, s

    def to_frame(self, pos):
        ox, oy, s = self._rect()
        return (pos.x() - ox) / s, (pos.y() - oy) / s

    def _shot(self):
        return self.win.prj.shot_at(self.win.cur)

    def _center(self, shot):
        ox, oy, s = self._rect()
        return ox + shot.x * s, oy + shot.y * s

    def _zone(self, pos):
        """'move' no ponto da boca, 'orbit' sobre o corpo da arma, None fora."""
        shot = self._shot()
        if not shot or not self.win.prj.params.get("show_gun", True):
            return None
        cx, cy = self._center(shot)
        if math.hypot(pos.x() - cx, pos.y() - cy) <= self.HANDLE + 3:
            return "move"
        ox, oy, s = self._rect()
        polys = [f[0] for f in gun_faces(shot, self.win.prj.params["gun"], self.win.src.W) if f[2]]
        for poly in polys:
            qp = QPolygonF([QPointF(ox + q[0] * s, oy + q[1] * s) for q in poly])
            if qp.containsPoint(pos, Qt.OddEvenFill):
                return "orbit"
            # tolerância: perto do contorno também pega (arma fina)
            if any(math.hypot(pos.x() - (ox + q[0] * s), pos.y() - (oy + q[1] * s)) < 10 for q in poly):
                return "orbit"
        return None

    # ---- desenho ----
    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(10, 10, 12))
        if not self.img:
            return
        ox, oy, s = self._rect()
        W, H = self.win.src.W, self.win.src.H
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(QRectF(ox, oy, W * s, H * s), self.img)
        if self.fit is not None:
            self._paint_fit(p, ox, oy, s)
            return
        tpts = self.win.prj.track.get(self.win.cur)
        if tpts and self.win.prj.params.get("show_gun", True) and not self.win.playing:
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(QPen(QColor(0, 0, 0, 200), 1))
            p.setBrush(QColor(255, 170, 40))
            for (tx, ty) in tpts:
                p.drawEllipse(QPointF(ox + tx * s, oy + ty * s), 2.5, 2.5)
        shot = self._shot()
        if not (shot and self.win.prj.params.get("show_gun", True) and not self.win.playing):
            return
        p.setRenderHint(QPainter.Antialiasing)
        _, _, axes = gun_mesh(shot, self.win.prj.params["gun"], W)
        T = lambda q: QPointF(ox + q[0] * s, oy + q[1] * s)
        green = QColor(61, 255, 90)
        faces = sorted(gun_faces(shot, self.win.prj.params["gun"], W), key=lambda f: -f[1])   # longe -> perto
        # arestas escondidas: finas e apagadas (dão a leitura de volume, como no modo raio-X dos apps 3D)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(61, 255, 90, 55), 1.0, Qt.DashLine))
        for pts, _, facing in faces:
            if not facing:
                p.drawPolygon(QPolygonF([T(q) for q in pts]))
        # faces visíveis: preenchimento translúcido + contorno firme
        for pts, _, facing in faces:
            if facing:
                p.setBrush(QColor(61, 255, 90, 26))
                p.setPen(QPen(QColor(61, 255, 90, 225), 1.3))
                p.drawPolygon(QPolygonF([T(q) for q in pts]))
        hv = self.drag[0] if self.drag else self.hover
        o = T((shot.x, shot.y))
        for key, col in (("z", QColor(70, 140, 255)), ("y", QColor(90, 230, 90)), ("x", QColor(255, 70, 70))):
            p.setPen(QPen(col, 2.2))
            p.drawLine(o, T(axes[key]))
        p.setPen(QPen(QColor(0, 0, 0, 200), 1.2))
        p.setBrush(QColor(255, 230, 80) if hv == "move" else green)
        p.drawEllipse(o, self.HANDLE if hv == "move" else self.HANDLE - 2, self.HANDLE if hv == "move" else self.HANDLE - 2)

    def _paint_fit(self, p, ox, oy, s):
        """Modo encaixe: pontos já clicados (numerados) e a instrução do próximo."""
        p.setRenderHint(QPainter.Antialiasing)
        pts = fit_points(self.win.prj.params["gun"])
        for i, (x, y) in enumerate(self.fit):
            c = QPointF(ox + x * s, oy + y * s)
            p.setPen(QPen(QColor(0, 0, 0, 220), 3))
            p.drawLine(c - QPointF(9, 0), c + QPointF(9, 0))
            p.drawLine(c - QPointF(0, 9), c + QPointF(0, 9))
            p.setPen(QPen(QColor(255, 170, 40), 1.4))
            p.drawLine(c - QPointF(9, 0), c + QPointF(9, 0))
            p.drawLine(c - QPointF(0, 9), c + QPointF(0, 9))
            p.drawText(c + QPointF(8, -6), f"{i + 1}  {pts[i][0]}")
        n = len(self.fit)
        msg = (f"Encaixe por pontos — clique {n + 1}/{len(pts)}: {pts[n][0]}" if n < len(pts) else "")
        msg += "   ·   Enter: encaixar (mín. 3)   ·   botão direito: desfaz   ·   Esc: cancela"
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 170))
        p.drawRect(QRectF(0, 0, self.width(), 30))
        p.setPen(QColor(255, 200, 90))
        p.drawText(QRectF(12, 0, self.width() - 24, 30), Qt.AlignVCenter | Qt.AlignLeft, msg)

    def start_fit(self):
        self.fit = []
        self.setCursor(Qt.CrossCursor)
        self.setFocus()
        self.update()

    def end_fit(self, apply):
        clicks, self.fit = self.fit, None
        self.setCursor(Qt.ArrowCursor)
        self.update()
        if apply and clicks and len(clicks) >= 3:
            self.win.apply_fit(clicks)

    def keyPressEvent(self, e):
        if self.fit is not None and e.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.end_fit(True)
        elif self.fit is not None and e.key() == Qt.Key_Escape:
            self.end_fit(False)
        else:
            super().keyPressEvent(e)

    # ---- mouse ----
    def mousePressEvent(self, e):
        win = self.win
        if win.playing:
            win.toggle_play()
        x, y = self.to_frame(e.position())
        if self.fit is not None:                                # modo encaixe: cada clique é um ponto
            if e.button() == Qt.RightButton:
                if self.fit:
                    self.fit.pop()
            else:
                self.fit.append((x, y))
                if len(self.fit) == len(fit_points(win.prj.params["gun"])):
                    self.end_fit(True)
                    return
            self.update()
            return
        if e.button() == Qt.RightButton:                       # arrastar = giro na tela; clique simples = apagar
            shot = self._shot()
            if shot:
                self.drag = ("roll", shot, e.position(), (shot.x, shot.y), gun_rot(shot.sw, shot.tl, shot.rl))
                self._moved = False
            return
        mods = e.modifiers()
        zone = self._zone(e.position())
        shot = self._shot()
        if not shot:
            tp = win.tracked_pose(win.cur)
            if tp and not (e.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier)):   # tracking: pose pronta
                win.prj.shots.append(Shot(win.cur, *tp))
                self.edited.emit()
                return
            prev = win.prj.pose_before(win.cur)
            shot = Shot(win.cur, x, y, *(prev.sw, prev.tl, prev.rl, prev.sc) if prev else (0, 0, 0, 3.0))
            win.prj.shots.append(shot)
            zone = "move"
        if mods & Qt.ControlModifier:
            zone = "orbit"
        elif mods & Qt.ShiftModifier:
            zone = "aim"
        elif zone is None:
            shot.x, shot.y, zone = x, y, "move"
        R0 = gun_rot(shot.sw, shot.tl, shot.rl)
        self.drag = (zone, shot, e.position(), (shot.x, shot.y), R0)
        self._moved = True
        self.setCursor(Qt.ClosedHandCursor)
        self.moving.emit()

    def mouseMoveEvent(self, e):
        if not self.drag:
            z = self._zone(e.position())
            if z != self.hover:
                self.hover = z
                self.setCursor({"move": Qt.SizeAllCursor, "orbit": Qt.OpenHandCursor}.get(z, Qt.ArrowCursor))
                self.update()
            return
        zone, shot, p0, (x0, y0), R0 = self.drag
        pos = e.position()
        dxs, dys = pos.x() - p0.x(), pos.y() - p0.y()           # em pixels do widget
        _, _, s = self._rect()
        if zone == "move":
            shot.x, shot.y = x0 + dxs / s, y0 + dys / s
        elif zone == "aim":
            if dxs * dxs + dys * dys < 36:
                return
            shot.sw, shot.tl = aim_from_drag(dxs, dys)
            shot.rl = 0.0
        elif zone == "orbit":                                   # trackball: arrastar gira a face voltada à câmera
            k = 0.45
            R = axis_rot("x", -dys * k) @ axis_rot("y", -dxs * k) @ R0
            shot.sw, shot.tl, shot.rl = euler_from_rot(R)
        elif zone == "roll":                                    # botão direito: gira no eixo da câmera
            if dxs * dxs + dys * dys < 9 and not self._moved:
                return
            self._moved = True
            R = axis_rot("z", -(dxs - dys) * 0.4) @ R0
            shot.sw, shot.tl, shot.rl = euler_from_rot(R)
        shot.tl = max(-89.9, min(89.9, shot.tl))
        self.moving.emit()

    def mouseReleaseEvent(self, e):
        if self.drag:
            if self.drag[0] == "roll" and not self._moved:      # clique direito sem arrastar: apaga
                self.drag = None
                self.win.delete_shot()
                return
            self.drag = None
            self.setCursor(Qt.ArrowCursor)
            self.edited.emit()

    def wheelEvent(self, e):
        shot = self._shot()
        if not shot:
            return
        steps = e.angleDelta().y() / 120
        shot.sc = max(0.2, min(40.0, shot.sc * (1.08 ** steps)))
        self.moving.emit()


# ---- linha do tempo -----------------------------------------------------------------------------------
class Timeline(QWidget):
    seek = Signal(int)

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.setFixedHeight(46)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(16, 17, 20))
        n = max(1, self.win.src.count)
        x = lambda f: (f + 0.5) / n * self.width()
        N = int(self.win.prj.params["smoke_frames"])
        for s in self.win.prj.shots:
            p.fillRect(int(x(s.frame)), 6, max(2, int(x(s.frame + N) - x(s.frame))), 10, QColor(160, 160, 170, 70))  # vida da fumaça
            p.fillRect(int(x(s.frame)) - 1, 4, 3, 30, QColor(255, 138, 42))
        p.fillRect(int(x(self.win.cur)) - 1, 0, 2, self.height(), QColor(255, 255, 255))

    def mousePressEvent(self, e):
        self._go(e)

    def mouseMoveEvent(self, e):
        self._go(e)

    def _go(self, e):
        self.seek.emit(int(e.position().x() / max(1, self.width()) * self.win.src.count))


# ---- exportação em segundo plano --------------------------------------------------------------------
class ExportJob(QThread):
    progress = Signal(int, int)
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, kind, src_path, size, fps, count, prj, out):
        super().__init__()
        self.kind, self.args, self.prj, self.out, self.stop = kind, (src_path, size, fps, count), prj, out, False

    def run(self):
        try:
            path, size, fps, count = self.args
            src = Source(path, size, fps, count) if path else Source(None, size, fps, count)
            dc = DepthCache(path) if path else None
            r = Renderer(self.prj, elements.load_library(), src.W, src.H, depth=(dc.get if dc else None))
            fn = export_composite if self.kind == "video" else export_alpha_pass
            out = fn(src, r, self.out, progress=lambda i, n: self.progress.emit(i, n), cancel=lambda: self.stop)
            self.done.emit(str(out))
        except Exception as e:  # noqa: BLE001
            self.failed.emit(str(e))


class TrackJob(QThread):
    """Tracking em segundo plano: máscara SAM 3.1 (se houver GPU) + pontos do encaixe."""
    progress = Signal(str, int, int)
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, src_path, key_frame, points, text, use_sam):
        super().__init__()
        self.args, self.stop = (src_path, key_frame, points, text, use_sam), False

    def run(self):
        try:
            path, key, pts, text, use_sam = self.args
            src = Source(path)
            masks = None
            if use_sam:
                self.progress.emit("SAM 3.1: achando e recortando a arma...", 0, 0)
                masks = SamTracker().masks(path, text, key, pts[0],
                                           progress=lambda n: self.progress.emit("SAM 3.1: máscaras", n, src.count),
                                           cancel=lambda: self.stop)
            tr, conf = track_points(src, key, pts, masks,
                                    progress=lambda i, n: self.progress.emit("Acompanhando os pontos", i, n),
                                    cancel=lambda: self.stop)
            self.done.emit({"track": tr, "conf": conf, "sam": bool(masks)})
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}")


class DepthJob(QThread):
    """Gera mapas de profundidade (Depth Anything 3) em segundo plano."""
    progress = Signal(int, int)
    done = Signal()
    failed = Signal(str)

    def __init__(self, src_path, engine, cache, frames):
        super().__init__()
        self.src_path, self.engine, self.cache, self.frames, self.stop = src_path, engine, cache, frames, False

    def run(self):
        try:
            src = Source(self.src_path)                  # leitor próprio (não disputa o da prévia)
            self.cache.generate(src, self.engine, self.frames, lambda i, n: self.progress.emit(i, n),
                                lambda: self.stop)
            self.done.emit()
        except Exception as e:  # noqa: BLE001
            self.failed.emit(str(e))


# ---- janela principal ---------------------------------------------------------------------------------
class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VFX Gun — Muzzle Flash & Ballistic VFX Compositor")
        self.resize(1500, 900)
        self.prj = Project()
        self.lib = elements.load_library()
        self.src = Source(None, (1920, 1080), 24.0, 120)
        self.depth_engine, self.dcache, self.show_depth, self._dver = DepthEngine(), None, False, 0
        self.cur, self.playing, self._cache, self._tpose = 0, False, {}, {}
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self._build()
        self.refresh()

    # -- interface --
    def _build(self):
        root = QWidget()
        lay = QHBoxLayout(root)
        left = QVBoxLayout()
        bar = QHBoxLayout()
        for text, fn in [("Abrir vídeo…", self.open_video), ("Fundo preto…", self.black_bg), ("Salvar projeto", self.save_project),
                         ("Abrir projeto", self.load_project)]:
            b = QPushButton(text)
            b.clicked.connect(fn)
            bar.addWidget(b)
        bar.addStretch()
        for text, fn in [("Exportar vídeo…", lambda: self.export("video")), ("Exportar passe alfa…", lambda: self.export("alpha"))]:
            b = QPushButton(text)
            b.setStyleSheet("background:#ff8a2a;color:#111;font-weight:600;padding:6px 12px")
            b.clicked.connect(fn)
            bar.addWidget(b)
        left.addLayout(bar)
        self.viewer = Viewer(self)
        self.viewer.edited.connect(self.refresh)
        self.viewer.moving.connect(self._on_moving)
        self._rt = QTimer(self, singleShot=True, interval=140)
        self._rt.timeout.connect(lambda: self.refresh() if not self.viewer.drag else self._rt.start())
        left.addWidget(self.viewer, 1)
        ctr = QHBoxLayout()
        for text, fn in [("◀", lambda: self.step(-1)), ("▶ / ❚❚", self.toggle_play), ("▶|", lambda: self.step(1)),
                         ("Apagar disparo", self.delete_shot)]:
            b = QPushButton(text)
            b.clicked.connect(fn)
            ctr.addWidget(b)
        self.info = QLabel()
        ctr.addWidget(self.info, 1)
        left.addLayout(ctr)
        self.timeline = Timeline(self)
        self.timeline.seek.connect(self.seek)
        left.addWidget(self.timeline)
        lay.addLayout(left, 1)

        side = QWidget()
        form = QVBoxLayout(side)
        g = QGroupBox("Arma 3D (guia, não renderiza)")
        f = QFormLayout(g)
        self.preset = NoWheelCombo()
        self.preset.addItem("Personalizado", "custom")
        for k, (label, _, _) in WEAPON_PRESETS.items():
            self.preset.addItem(label, k)
        self.preset.setToolTip("Visual do disparo por arma: forma, tamanho, pétalas, faíscas e cadência da rajada.")
        self.preset.activated.connect(lambda i: self.apply_preset(self.preset.itemData(i)))
        f.addRow("Predefinição", self.preset)
        self.gun = NoWheelCombo()
        self.gun.addItems(list(GUNS))
        self.gun.setCurrentText(self.prj.params["gun"])
        self.gun.currentTextChanged.connect(lambda t: (self.track_text.setText(SAM_PROMPTS.get(t, "pistol")), self._set("gun", t)))
        f.addRow("Modelo", self.gun)
        self.show_gun = QCheckBox()
        self.show_gun.setChecked(True)
        self.show_gun.toggled.connect(lambda v: self._set("show_gun", v))
        f.addRow("Mostrar arma", self.show_gun)
        bfit = QPushButton("Encaixar por pontos (P)")
        bfit.setToolTip("Clique a boca do cano e mais 2 ou 3 pontos visíveis da arma; o app calcula a pose 3D.")
        bfit.clicked.connect(self.viewer.start_fit)
        f.addRow(bfit)
        self.track_text = QLineEdit(SAM_PROMPTS.get(self.prj.params["gun"], "pistol"))
        self.track_text.setToolTip("Nome do objeto para o SAM 3.1 achar e recortar no vídeo (em inglês).")
        f.addRow("Objeto (SAM 3.1)", self.track_text)
        btr = QPushButton("Rastrear arma (T)")
        btr.setToolTip("Usa o último encaixe por pontos como quadro-chave e acompanha a arma pelo plano.")
        btr.clicked.connect(self.track_gun)
        f.addRow(btr)
        self.track_info = QLabel()
        self.track_info.setWordWrap(True)
        self.track_info.setStyleSheet("color:#8a8f98")
        f.addRow(self.track_info)
        self.pose = {}
        for key, label, lo, hi, step in [("sw", "Varredura (°)", -180, 180, 1), ("tl", "Inclinação (°)", -89, 89, 1),
                                         ("rl", "Giro (°)", -180, 180, 1), ("sc", "Escala da arma", 0.3, 20, 0.05)]:
            sp = NoWheelSpin()
            sp.setRange(lo, hi)
            sp.setSingleStep(step)
            sp.setDecimals(2 if step < 1 else 0)
            sp.valueChanged.connect(lambda v, k=key: self._set_pose(k, v))
            sp.editingFinished.connect(lambda: self.viewer.setFocus())      # setas voltam a navegar quadros
            self.pose[key] = sp
            f.addRow(label, sp)
        form.addWidget(g)

        g = QGroupBox("Efeito")
        f = QFormLayout(g)
        self.ambient = NoWheelCombo()
        self.ambient.addItem("Personalizado", "custom")
        for k, (label, _) in AMBIENTS.items():
            self.ambient.addItem(label, k)
        self.ambient.activated.connect(lambda i: self.apply_ambient(self.ambient.itemData(i)))
        f.addRow("Ambiente", self.ambient)
        self.sliders, self.choices = {}, {}
        groups = {"Efeito": f}
        order = ["Flash", "Pétalas", "Faíscas e glow", "Câmera", "Saída", "Rajada"]
        for name in order:
            gb = QGroupBox(name)
            groups[name] = QFormLayout(gb)
            groups[name]._box = gb
        for key, (label, grp, opts) in CHOICES.items():            # combos (perfil da pluma, composição)
            cb = NoWheelCombo()
            for val, txt in opts:
                cb.addItem(txt, val)
            cb.activated.connect(lambda i, k=key, c=cb: self._set(k, c.itemData(i)))
            self.choices[key] = cb
            groups[grp].addRow(label, cb)
        for key, label, lo, hi, step, default in PARAMS:
            f = groups[PARAM_GROUPS.get(key, "Efeito")]
            row = QHBoxLayout()
            sl = NoWheelSlider(Qt.Horizontal)
            sl.setRange(0, 1000)
            val = QLabel()
            val.setMinimumWidth(42)
            sl.valueChanged.connect(lambda pos, k=key, lo=lo, hi=hi, st=step, lab=val: self._slider(k, lo, hi, st, pos, lab))
            sl.sliderReleased.connect(lambda: self.viewer.setFocus())
            row.addWidget(sl)
            row.addWidget(val)
            self.sliders[key] = (sl, lo, hi, val)
            f.addRow(label, row)
        form.addWidget(g)
        self.mask_cb = QCheckBox("Máscara automática pela profundidade")
        self.mask_cb.setToolTip("O que está na frente da arma tapa o flash, as faíscas e a fumaça (precisa do mapa).")
        self.mask_cb.setChecked(self.prj.params.get("mask_depth", True))
        self.mask_cb.toggled.connect(lambda v: self._set("mask_depth", v))
        groups["Saída"].insertRow(0, self.mask_cb)
        self.curve = ProfileEditor(self.prj.params.get("profile_pts") or [0.75, 1.0, 0.85, 0.7, 0.55, 0.35])
        self.curve.setToolTip("Curva livre da pluma: arraste os pontos (vale com o perfil 'Curva livre').")
        self.curve.changed.connect(self._curve_changed)
        groups["Flash"].insertRow(1, "Curva livre", self.curve)
        crow = QHBoxLayout()
        self.color_btn = QPushButton("Escolher cor…")
        self.color_btn.clicked.connect(self._pick_color)
        ctemp = QPushButton("Usar temperatura")
        ctemp.clicked.connect(lambda: (self._set("flash_color", None), self._show_color()))
        crow.addWidget(self.color_btn)
        crow.addWidget(ctemp)
        groups["Flash"].insertRow(2, "Cor do flash", crow)
        bburst = QPushButton("Criar rajada a partir deste quadro (R)")
        bburst.setToolTip("Cria os disparos na cadência escolhida; usa a pose do tracking quando houver.")
        bburst.clicked.connect(self.make_burst)
        groups["Rajada"].addRow(bburst)
        for name in order:
            form.addWidget(groups[name]._box)

        g = QGroupBox("Profundidade (Depth Anything 3)")
        f = QFormLayout(g)
        self.use_depth = QCheckBox("Luz e sombra pela profundidade")
        self.use_depth.setChecked(self.prj.params.get("depth_light", True))
        self.use_depth.toggled.connect(lambda v: self._set("depth_light", v))
        f.addRow(self.use_depth)
        self.see_depth = QCheckBox("Ver mapa de profundidade")
        self.see_depth.toggled.connect(self._toggle_depth_view)
        f.addRow(self.see_depth)
        row = QHBoxLayout()
        b1 = QPushButton("Gerar: quadro atual")
        b1.clicked.connect(lambda: self.gen_depth(False))
        b2 = QPushButton("Gerar: vídeo todo")
        b2.clicked.connect(lambda: self.gen_depth(True))
        row.addWidget(b1)
        row.addWidget(b2)
        f.addRow(row)
        self.depth_info = QLabel()
        self.depth_info.setWordWrap(True)
        self.depth_info.setStyleSheet("color:#8a8f98")
        f.addRow(self.depth_info)
        form.addWidget(g)

        g = QGroupBox("Fumaça")
        f = QFormLayout(g)
        self.smoke = NoWheelCombo()
        f.addRow("Tipo", self.smoke)
        self.smoke.currentIndexChanged.connect(lambda _: self._set("smoke_source", self.smoke.currentData()))
        b = QPushButton("Importar elemento…")
        b.clicked.connect(self.import_element)
        f.addRow(b)
        hint = QLabel("Fumaça real filmada com alfa (ex.: ActionVFX Gun Smoke). No automático, o app usa o "
                      "elemento do ângulo da arma 3D (front / angled / side); sem ele, fumaça procedural.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#8a8f98")
        f.addRow(hint)
        form.addWidget(g)
        help_ = QLabel("Esquerdo fora da arma ou no ponto: posição · esquerdo sobre a arma: gira em 3D · "
                       "direito arrastando: gira na tela · roda: escala · direito/Delete: apaga · "
                       "← →: quadro · Espaço: play")
        help_.setWordWrap(True)
        help_.setStyleSheet("color:#8a8f98")
        form.addWidget(help_)
        form.addStretch()
        scroll = QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(430)
        lay.addWidget(scroll)
        self.setCentralWidget(root)
        self._fill_smoke_list()
        self._sync_sliders()
        self._update_depth_info()
        self._update_track_info()
        for key, fn in [(Qt.Key_Left, lambda: self.step(-1)), (Qt.Key_Right, lambda: self.step(1)),
                        (Qt.Key_Space, self.toggle_play), (Qt.Key_Delete, self.delete_shot),
                        (Qt.Key_P, self.viewer.start_fit), (Qt.Key_T, self.track_gun),
                        (Qt.Key_R, self.make_burst)]:
            QShortcut(QKeySequence(key), self, activated=fn)

    def _fill_smoke_list(self):
        self.smoke.blockSignals(True)
        self.smoke.clear()
        self.smoke.addItem("Real: automático pelo ângulo", "auto")
        for name, e in self.lib.items():
            self.smoke.addItem(f"Real: {name} ({e.angle})", f"el:{name}")
        self.smoke.addItem("Procedural", "procedural")
        i = self.smoke.findData(self.prj.params.get("smoke_source", "auto"))
        self.smoke.setCurrentIndex(max(0, i))
        self.smoke.blockSignals(False)

    def _sync_sliders(self):
        for key, (sl, lo, hi, val) in self.sliders.items():
            v = self.prj.params[key]
            sl.blockSignals(True)
            sl.setValue(int((v - lo) / (hi - lo) * 1000))
            sl.blockSignals(False)
            val.setText(f"{v:g}")
        self.gun.setCurrentText(self.prj.params["gun"])
        for key, cb in self.choices.items():
            cb.setCurrentIndex(max(0, cb.findData(self.prj.params.get(key))))
        self.mask_cb.setChecked(self.prj.params.get("mask_depth", True))
        self.curve.set_points(self.prj.params.get("profile_pts") or [0.75, 1.0, 0.85, 0.7, 0.55, 0.35])
        self._show_color()
        self.ambient.setCurrentIndex(max(0, self.ambient.findData(self.prj.params.get("ambient", "custom"))))
        self.preset.setCurrentIndex(max(0, self.preset.findData(self.prj.params.get("preset", "custom"))))

    def _apply_look(self):
        """Combina predefinição da arma (visual do disparo) + ambiente (luz/fumaça) sem um apagar o outro."""
        P = self.prj.params
        wp = WEAPON_PRESETS.get(P.get("preset", "custom"))
        amb = P.get("ambient", "custom")
        if wp:
            P.update(wp[2])
            if amb in AMBIENTS:
                for k, f in AMBIENT_LOOK_SCALE[amb].items():
                    v = wp[2].get(k, P[k]) * f
                    P[k] = int(round(v)) if isinstance(P[k], int) else round(v, 3)
        if amb in AMBIENTS:
            src = AMBIENTS[amb][1]
            P.update({k: v for k, v in src.items() if (k in AMBIENT_ENV_KEYS or not wp)})

    def apply_preset(self, key):
        """Predefinição de arma: troca o modelo da guia e o visual do disparo (ajuste fino continua livre)."""
        self.prj.params["preset"] = key
        if key in WEAPON_PRESETS:
            self.gun.setCurrentText(WEAPON_PRESETS[key][1])
        self._apply_look()
        self._sync_sliders()
        self.refresh()
        self.viewer.setFocus()

    def apply_ambient(self, key):
        """Preset Dia/Noite: ajusta os sliders de uma vez; ajustes finos manuais continuam livres."""
        self.prj.params["ambient"] = key
        self._apply_look()
        self._sync_sliders()
        self.refresh()
        self.viewer.setFocus()

    def _slider(self, key, lo, hi, step, pos, lab):
        v = lo + (hi - lo) * pos / 1000
        v = round(v / step) * step
        v = int(v) if float(step).is_integer() else round(v, 3)
        self.prj.params[key] = v
        lab.setText(f"{v:g}")
        self.refresh()

    # -- rajada (keyframer) --
    def _curve_changed(self, pts):
        self.prj.params["profile_pts"] = pts
        if self.prj.params.get("flash_profile") != "custom":           # mexer na curva já ativa a curva livre
            self.prj.params["flash_profile"] = "custom"
            self.choices["flash_profile"].setCurrentIndex(self.choices["flash_profile"].findData("custom"))
        self.refresh()

    def _pick_color(self):
        cur = self.prj.params.get("flash_color") or [255, 214, 170]
        c = QColorDialog.getColor(QColor(*cur), self, "Cor base do flash")
        if c.isValid():
            self._set("flash_color", [c.red(), c.green(), c.blue()])
            self._show_color()

    def _show_color(self):
        fc = self.prj.params.get("flash_color")
        self.color_btn.setStyleSheet(f"background: rgb({fc[0]},{fc[1]},{fc[2]}); color: black" if fc else "")
        self.color_btn.setText("Cor escolhida" if fc else "Escolher cor…")

    def make_burst(self):
        """Cria `rounds` disparos a partir do quadro atual, espaçados pela cadência (tiros/s) e pelo fps do
        vídeo. A pose vem do tracking em cada quadro; sem tracking, copia a do disparo atual/anterior."""
        rate, rounds = float(self.prj.params["fire_rate"]), int(self.prj.params["rounds"])
        base = self.prj.shot_at(self.cur) or self.prj.pose_before(self.cur)
        if not base and not self.prj.track:
            QMessageBox.information(self, "Rajada", "Crie (ou encaixe com P) o primeiro disparo neste quadro.")
            return
        step = self.src.fps / max(rate, 0.1)
        made = 0
        for i in range(rounds):
            n = int(round(self.cur + i * step))
            if n >= self.src.count:
                break
            if self.prj.shot_at(n):
                continue
            tp = self.tracked_pose(n)
            if tp:
                self.prj.shots.append(Shot(n, *tp))
            else:
                self.prj.shots.append(Shot(n, base.x, base.y, base.sw, base.tl, base.rl, base.sc))
            made += 1
        self.refresh()
        self.statusBar().showMessage(f"Rajada: {made} disparos a {rate:g} tiros/s"
                                     + (" com a pose do tracking" if self.prj.track else ""), 8000)

    # -- tracking --
    def _update_track_info(self):
        ok, why = SamTracker.available()
        n = len(self.prj.track)
        key = self.prj.fit_key
        t = (f"Quadro-chave: {key['frame']} ({len(key['points'])} pontos). " if key else
             "Primeiro encaixe a arma por pontos (P) num quadro nítido. ")
        t += f"{n} quadros rastreados. " if n else ""
        t += "SAM 3.1: " + why + ("." if ok else " (rastreia só pelos pontos).")
        self.track_info.setText(t)

    def tracked_pose(self, n):
        """Pose da arma no quadro n pelo tracking (calcula e guarda)."""
        pts = self.prj.track.get(n)
        if not pts or not self.prj.fit_key:
            return None
        if n not in self._tpose:
            sw, tl, rl, sc, _ = solve_pose(self.prj.params["gun"], pts, self.src.W)
            self._tpose[n] = (pts[0][0], pts[0][1], round(sw, 2), round(tl, 2), round(rl, 2), round(sc, 3))
        return self._tpose[n]

    def track_gun(self):
        key = self.prj.fit_key
        if not key or not self.src.path:
            QMessageBox.information(self, "Rastrear arma",
                                    "Abra um vídeo e encaixe a arma por pontos (P) num quadro em que ela esteja nítida.")
            return
        if self.playing:
            self.toggle_play()
        use_sam, _ = SamTracker.available()
        job = TrackJob(self.src.path, key["frame"], key["points"], self.track_text.text().strip() or "pistol", use_sam)
        dlg = QProgressDialog("Rastreando a arma...", "Cancelar", 0, self.src.count, self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.canceled.connect(lambda: setattr(job, "stop", True))

        def prog(msg, i, n):
            dlg.setLabelText(msg)
            dlg.setMaximum(max(n, 1))
            dlg.setValue(i)
        job.progress.connect(prog)

        def fin(res):
            dlg.close()
            self.prj.track = {int(k): [list(map(float, q)) for q in v] for k, v in res["track"].items()}
            self._tpose = {}
            low = sorted(k for k, c in res["conf"].items() if c < 0.5)
            for sh in self.prj.shots:                                 # disparos existentes seguem a arma
                tp = self.tracked_pose(sh.frame)
                if tp:
                    sh.x, sh.y, sh.sw, sh.tl, sh.rl, sh.sc = tp
            self._update_track_info()
            self.refresh()
            msg = (f"Arma rastreada em {len(self.prj.track)} quadros"
                   + (" com SAM 3.1" if res["sam"] else " (só pontos)")
                   + (f" · confira os quadros {low[0]}-{low[-1]} (pouca textura)" if low else ""))
            self.statusBar().showMessage(msg, 15000)
        job.done.connect(fin)
        job.failed.connect(lambda m: (dlg.close(), QMessageBox.critical(self, "Rastrear arma", m)))
        self._tjob = job
        job.start()

    def apply_fit(self, clicks):
        """Calcula a pose pelos pontos clicados e aplica no disparo do quadro atual (cria se não houver)."""
        gun = self.prj.params["gun"]
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            sw, tl, rl, sc, err = solve_pose(gun, clicks, self.src.W)
        finally:
            QApplication.restoreOverrideCursor()
        shot = self.prj.shot_at(self.cur)
        if not shot:
            shot = Shot(self.cur, *clicks[0])
            self.prj.shots.append(shot)
        shot.x, shot.y = clicks[0]
        shot.sw, shot.tl, shot.rl, shot.sc = round(sw, 2), round(tl, 2), round(rl, 2), round(sc, 3)
        self.prj.fit_key = {"frame": self.cur, "points": [list(map(float, c)) for c in clicks]}
        self._update_track_info()
        self.refresh()
        self.statusBar().showMessage(
            f"Arma encaixada por {len(clicks)} pontos · erro médio {err:.1f} px"
            + ("  (alto: confira os pontos ou ajuste no mouse)" if err > 8 else "")
            + ("  · com 3 pontos a pose pode ficar ambígua; use os 4 para precisão" if len(clicks) == 3 else ""), 10000)

    def _on_moving(self):
        """Arraste/roda: redesenha só a guia (fluido) e os campos; o efeito vem quando o mouse para."""
        shot = self.prj.shot_at(self.cur)
        for k, sp in self.pose.items():
            sp.blockSignals(True)
            sp.setValue(getattr(shot, k) if shot else 0)
            sp.setEnabled(bool(shot))
            sp.blockSignals(False)
        self.viewer.update()
        self.timeline.update()
        if not self.viewer.drag:
            self._rt.start()

    def _set(self, key, v):
        self.prj.params[key] = v
        self.refresh()

    def _set_pose(self, key, v):
        s = self.prj.shot_at(self.cur)
        if s and abs(getattr(s, key) - v) > 1e-6:
            setattr(s, key, v)
            self.refresh(sync_pose=False)

    # -- navegação --
    def seek(self, n):
        self.cur = max(0, min(self.src.count - 1, n))
        self.refresh()

    def step(self, d):
        if self.playing:
            self.toggle_play()
        self.seek(self.cur + d)

    def toggle_play(self):
        self.playing = not self.playing
        if self.playing:
            if self.cur >= self.src.count - 1:
                self.cur = 0
            self.timer.start(int(1000 / self.src.fps))
        else:
            self.timer.stop()
            self.refresh()

    def _tick(self):
        if self.cur >= self.src.count - 1:
            self.toggle_play()
            return
        self.cur += 1
        self.refresh(from_play=True)

    def delete_shot(self):
        self.prj.shots = [s for s in self.prj.shots if s.frame != self.cur]
        self.refresh()

    # -- prévia --
    def refresh(self, sync_pose=True, from_play=False):
        # cache dos quadros do play: a 1ª passada calcula, as seguintes tocam em tempo real.
        # Qualquer edição (fora do play) invalida o cache.
        f = min(1.0, (PREVIEW_MAX_W // 2 if self.playing else PREVIEW_MAX_W) / self.src.W)   # play: prévia leve
        sig = hash((self._dver, self.show_depth, tuple(sorted((k, str(v)) for k, v in self.prj.params.items())),
                    tuple((s.frame, s.x, s.y, s.sw, s.tl, s.rl, s.sc) for s in self.prj.shots), id(self.src)))
        key = (self.cur, f, sig)                      # editar algo muda a assinatura: o cache antigo não é usado
        img = self._cache.get(key)
        if img is None:
            base = self.src.frame(self.cur)
            if f < 1:
                base = cv2.resize(base, (int(self.src.W * f), int(self.src.H * f)), interpolation=cv2.INTER_AREA)
            r = Renderer(scaled_project(self.prj, f), self.lib, base.shape[1], base.shape[0],
                         depth=(self.dcache.get if self.dcache else None))
            D = self.dcache.get(self.cur) if (self.show_depth and self.dcache) else None
            if D is not None:
                g = cv2.resize(depth_preview(D), (base.shape[1], base.shape[0]))
                img = to_qimage(np.dstack([g, g, g]))
            else:
                img = to_qimage(r.composite(base, self.cur))
            if len(self._cache) > 3000:
                self._cache.clear()
            self._cache[key] = img
        self.viewer.set_image(img)
        shot = self.prj.shot_at(self.cur)
        if sync_pose:
            for k, sp in self.pose.items():
                sp.blockSignals(True)
                sp.setValue(getattr(shot, k) if shot else 0)
                sp.setEnabled(bool(shot))
                sp.blockSignals(False)
        n = len(self.prj.shots)
        self.info.setText(f"  quadro {self.cur} / {self.src.count - 1} · {self.cur / self.src.fps:.2f} s · "
                          f"{self.src.W}×{self.src.H} @ {self.src.fps:.3f} fps · {n} disparo{'s' if n != 1 else ''}"
                          + ("  · disparo neste quadro" if shot else ""))
        self.timeline.update()

    # -- arquivos --
    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "Abrir vídeo", "", "Vídeo (*.mov *.mp4 *.mkv *.avi);;Todos (*)")
        if path:
            self.set_source(Source(path))

    def black_bg(self):
        txt, ok = QInputDialog.getText(self, "Fundo preto", "largura x altura, fps, segundos", text="1920x1080, 24, 5")
        if not ok:
            return
        try:
            wh, fps, secs = [t.strip() for t in txt.split(",")]
            w, h = (int(v) for v in wh.lower().split("x"))
            self.set_source(Source(None, (w, h), float(fps), int(float(fps) * float(secs))))
        except ValueError:
            QMessageBox.warning(self, "Fundo preto", "Formato: 1920x1080, 24, 5")

    def save_project(self):
        path, _ = QFileDialog.getSaveFileName(self, "Salvar projeto", "projeto.vfxgun.json", "Projeto (*.json)")
        if path:
            self.prj.save(path)

    def load_project(self):
        path, _ = QFileDialog.getOpenFileName(self, "Abrir projeto", "", "Projeto (*.json)")
        if path:
            self.prj = Project.load(path)
            self._tpose = {}
            self.use_depth.setChecked(self.prj.params.get("depth_light", True))
            self._sync_sliders()
            self._fill_smoke_list()
            self._update_track_info()
            self.refresh()

    def import_element(self):
        path, _ = QFileDialog.getOpenFileName(self, "Importar elemento de fumaça", "", "Vídeo (*.mov *.mp4);;Todos (*)")
        if not path:
            return
        angle, ok = QInputDialog.getItem(self, "Ângulo do elemento", "Ângulo:", ["front", "angled", "side"], 1, False)
        if not ok:
            return
        rec, ok = QInputDialog.getDouble(self, "Velocidade de gravação",
                                         "Gravado a quantos fps? (ActionVFX = 96; 0 = arquivo já em tempo real)", 96, 0, 2000, 2)
        if not ok:
            return
        name = "".join(c if c.isalnum() or c in "_-" else "_" for c in Path(path).stem)
        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            meta = elements.import_element(path, name, angle, rec)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Importar elemento", str(e))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.lib = elements.load_library()
        self._fill_smoke_list()
        self.refresh()
        QMessageBox.information(self, "Importar elemento", f"{name} ({angle}): {meta['frames']} quadros em tempo real.")

    # -- profundidade --
    def set_source(self, src):
        self.src, self.cur, self._cache = src, 0, {}
        self.dcache = DepthCache(src.path) if src.path else None
        self._update_depth_info()
        self.refresh()

    def _update_depth_info(self):
        if not self.depth_engine.available():
            t = "Modelo não encontrado em modelos/ (ou falta o onnxruntime)."
        elif not self.dcache:
            t = "Abra um vídeo para gerar a profundidade."
        else:
            n = len(self.dcache.frames())
            t = (f"{n} de {self.src.count} quadros com mapa. Quadros sem mapa usam o mais próximo."
                 if n else "Sem mapa ainda: a luz usa o modo simples (radial).")
        self.depth_info.setText(t + f"  Modelo: {self.depth_engine.path.parent.name if self.depth_engine.path else '—'}")

    def _toggle_depth_view(self, v):
        self.show_depth = v
        self.refresh()

    def gen_depth(self, all_frames):
        if not self.depth_engine.available() or not self.dcache:
            self._update_depth_info()
            QMessageBox.information(self, "Profundidade", self.depth_info.text())
            return
        frames = list(range(self.src.count)) if all_frames else [self.cur]
        job = DepthJob(self.src.path, self.depth_engine, self.dcache, frames)
        dlg = QProgressDialog("Gerando profundidade (Depth Anything 3, CPU)…", "Cancelar", 0, len(frames), self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.canceled.connect(lambda: setattr(job, "stop", True))
        job.progress.connect(lambda i, n: dlg.setValue(i))

        def fin():
            dlg.close()
            self._dver += 1
            self._update_depth_info()
            self.refresh()
        job.done.connect(fin)
        job.failed.connect(lambda m: (dlg.close(), QMessageBox.critical(self, "Profundidade", m)))
        self._djob = job
        job.start()

    def export(self, kind):
        if not self.prj.shots:
            QMessageBox.information(self, "Exportar", "Crie pelo menos um disparo (clique sobre o vídeo).")
            return
        if kind == "video":
            out, _ = QFileDialog.getSaveFileName(self, "Exportar vídeo composto", "vfx_comp.mp4",
                                                 "MP4 H.264 (*.mp4);;MOV ProRes 422 HQ (*.mov)")
        else:
            out = QFileDialog.getExistingDirectory(self, "Pasta para a sequência PNG com alfa")
        if not out:
            return
        if self.playing:
            self.toggle_play()
        prj = Project(dict(self.prj.params), [replace(s) for s in self.prj.shots])
        job = ExportJob(kind, self.src.path, (self.src.W, self.src.H), self.src.fps, self.src.count, prj, out)
        dlg = QProgressDialog("Exportando…", "Cancelar", 0, self.src.count, self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.canceled.connect(lambda: setattr(job, "stop", True))
        job.progress.connect(lambda i, n: dlg.setValue(i))
        job.done.connect(lambda p: (dlg.close(), QMessageBox.information(self, "Exportar", f"Pronto:\n{p}")))
        job.failed.connect(lambda m: (dlg.close(), QMessageBox.critical(self, "Exportar", m)))
        self._job = job
        job.start()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    w = Main()
    if len(sys.argv) > 1:                       # python app.py video.mov
        w.set_source(Source(sys.argv[1]))
        if len(sys.argv) > 2 and sys.argv[2].endswith(".json"):   # python app.py video.mov projeto.json
            w.prj = Project.load(sys.argv[2])
            w.use_depth.setChecked(w.prj.params.get("depth_light", True))
            w._sync_sliders()
            w._update_track_info()
            w.refresh()
    w.showMaximized()                           # cabe em qualquer tela; o painel lateral rola
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
