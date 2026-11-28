"""Dados do projeto: parâmetros, disparos e a arma 3D guia (não renderiza)."""
import json
import math
from dataclasses import dataclass, asdict, field

import numpy as np

# ---- parâmetros (nome, rótulo, mín, máx, passo, padrão) -------------------------------------------
PARAMS = [
    ("scale", "Escala do efeito", 0.2, 4.0, 0.05, 1.0),
    ("temp", "Temperatura de cor", 0.0, 1.0, 0.01, 0.35),          # 0 = laranja profundo, 1 = amarelo-branco
    ("bright", "Intensidade do flash", 0.1, 2.0, 0.05, 0.6),
    ("flash_opacity", "Opacidade do flash", 0.1, 1.0, 0.01, 1.0),
    ("flash_tail", "Resíduo do flash em t+1", 0.0, 0.5, 0.01, 0.15),
    ("light", "Luz na cena", 0.0, 2.0, 0.05, 0.6),
    ("light_size", "Alcance da luz (× arma)", 0.1, 4.0, 0.05, 1.2),  # raio em comprimentos da arma na tela
    ("light_add", "Luz aditiva (Screen)", 0.0, 1.0, 0.01, 0.0),    # 0 = só ilumina o que existe; 1 = Screen pleno
    ("sparks", "Faíscas", 0, 80, 1, 10),
    ("smoke_opacity", "Opacidade da fumaça", 0.0, 1.0, 0.01, 0.85),
    ("smoke_frames", "Duração da fumaça (qd)", 4, 120, 1, 30),
    ("smoke_size", "Tamanho da fumaça", 0.3, 3.0, 0.05, 1.0),
    ("smoke_tone", "Tom da fumaça (escura→clara)", 0.0, 1.0, 0.01, 0.5),   # 1 = cinza-claro azulado
    ("smoke_turb", "Turbulência da fumaça", 0.0, 1.0, 0.01, 0.5),
    ("smoke_warm", "Tingimento quente em t", 0.0, 1.0, 0.01, 0.85),
    ("shadow", "Sombra (profundidade)", 0.0, 1.0, 0.01, 0.8),
    ("depth_range", "Tolerância da sombra", 0.2, 4.0, 0.05, 1.0),  # folga da oclusão (maior = menos sombra)
    ("heat", "Deslocamento de ar", 0.0, 1.0, 0.01, 0.2),
    ("seed", "Seed", 0, 9999, 1, 1),
]
DEFAULTS = {p[0]: p[5] for p in PARAMS}
DEFAULTS.update(gun="Pistola", smoke_source="auto", show_gun=True, ambient="custom", depth_light=True)

# Ambientes calibrados para pistola moderna (pólvora sem fumaça). Ajustam os sliders; o usuário refina depois.
AMBIENTS = {
    "day": ("Dia (ambiente claro)", dict(
        scale=0.75, temp=0.85, bright=0.5, flash_opacity=0.48, flash_tail=0.0,
        light=0.2, light_size=0.3, light_add=0.0, sparks=2,
        smoke_opacity=0.22, smoke_frames=15, smoke_size=0.8, smoke_tone=0.85, smoke_turb=0.12, smoke_warm=0.15,
        heat=0.15)),
    "night": ("Noite / interno (ambiente escuro)", dict(
        scale=1.1, temp=0.2, bright=1.25, flash_opacity=1.0, flash_tail=0.1,
        light=0.85, light_size=2.2, light_add=0.6, sparks=9,
        smoke_opacity=0.12, smoke_frames=18, smoke_size=1.0, smoke_tone=0.2, smoke_turb=0.5, smoke_warm=1.0,
        heat=0.25)),
}


@dataclass
class Shot:
    """Um disparo: quadro, boca do cano (px) e pose 3D da arma (graus); sc = escala da arma."""
    frame: int
    x: float
    y: float
    sw: float = 0.0     # varredura (eixo vertical: vira para a câmera)
    tl: float = 0.0     # inclinação (sobe/desce o cano)
    rl: float = 0.0     # giro no eixo do cano
    sc: float = 3.0


@dataclass
class Project:
    params: dict = field(default_factory=lambda: dict(DEFAULTS))
    shots: list = field(default_factory=list)

    def save(self, path):
        with open(path, "w", encoding="utf8") as f:
            json.dump({"params": self.params, "shots": [asdict(s) for s in self.shots]}, f, indent=1)

    @staticmethod
    def load(path):
        d = json.load(open(path, encoding="utf8"))
        p = Project(dict(DEFAULTS))
        p.params.update(d.get("params", {}))
        p.shots = [Shot(**s) for s in d.get("shots", [])]
        return p

    def shot_at(self, n):
        return next((s for s in self.shots if s.frame == n), None)

    def pose_before(self, n):
        """Pose da arma do disparo mais recente até o quadro n (para criar o próximo igual)."""
        prev = [s for s in self.shots if s.frame <= n]
        return max(prev, key=lambda s: s.frame) if prev else None


# ---- arma 3D guia ----------------------------------------------------------------------------------
# Perfis laterais (y para cima), boca do cano em (0,0), arma para trás (x negativo). Unidade: 1% de um fuzil.
GUNS = {
    "Pistola": (1.8, [(0, 2.2), (-26, 2.2), (-27, 1), (-27, -1.2), (-24.5, -2), (-29, -14), (-22, -15), (-18.5, -4.5),
                      (-14, -4.5), (-12, -2.2), (0, -2.2)]),
    "Fuzil": (2.2, [(0, 1), (-20, 1), (-20, 2.4), (-41, 2.4), (-41, 3.6), (-45, 3.6), (-46, 7.5), (-50, 7.5), (-50, 4),
                    (-60, 4), (-62, 4.8), (-77, 4.8), (-79, 3.4), (-97, 4.6), (-100, 3.8), (-100, -7.2), (-96, -8),
                    (-84, -3.4), (-77, -2.6), (-73, -2.6), (-70, -12.5), (-64.5, -12.5), (-66, -3.2), (-60, -3.2),
                    (-56.5, -12), (-50.5, -11), (-52, -3), (-41, -2.2), (-41, -1), (-20, -1), (-20, -0.8), (0, -0.8)]),
    "Fuzil AK": (2.2, [(0, 0.9), (-28, 0.9), (-28, 2.6), (-44, 2.6), (-46, 4.2), (-49, 4.2), (-49, 2.6), (-74, 2.6),
                       (-77, 1.5), (-100, 3.2), (-100, -6.5), (-96, -7.2), (-80, -2.6), (-74, -2.4), (-71, -11), (-66, -11),
                       (-67, -2.4), (-62, -2.4), (-56, -12.5), (-51, -13), (-52, -3.5), (-44, -2), (-28, -2), (-28, -0.9),
                       (0, -0.9)]),
    "Submetralhadora": (2.4, [(0, 1), (-10, 1), (-10, 3.4), (-44, 3.4), (-46, 2), (-58, 2.8), (-58, -4), (-55, -4.4),
                              (-46, -1.5), (-38, -1.5), (-35, -11.5), (-30, -11.5), (-31, -1.8), (-26, -1.8), (-25, -13),
                              (-20, -13), (-21, -1.8), (-10, -1.6), (-10, -0.9), (0, -0.9)]),
    "Escopeta": (2.4, [(0, 1.4), (-46, 1.4), (-46, 2.6), (-62, 2.6), (-66, 1.8), (-100, 4), (-100, -6), (-96, -7),
                       (-82, -2.6), (-74, -2.6), (-71, -10), (-66, -10), (-67, -2.6), (-62, -2.6), (-62, -1.6), (-48, -1.6),
                       (-48, -4.2), (-26, -4.2), (-26, -1.6), (-4, -1.6), (-4, -0.4), (0, -0.4)]),
}


def gun_length(name):
    return -min(p[0] for p in GUNS.get(name, GUNS["Pistola"])[1])


def gun_rot(sw, tl, rl):
    """R = Ry(varredura) · Rz(inclinação) · Rx(giro); y para cima, z para longe da câmera."""
    s, t, r = (math.radians(v) for v in (sw, tl, rl))
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Rz = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(s), 0, math.sin(s)], [0, 1, 0], [-math.sin(s), 0, math.cos(s)]])
    return Ry @ Rz @ Rx


def gun_basis(shot):
    """Eixo do cano (F) e 'cima' da arma (Up) em coordenadas de TELA (x direita, y para baixo, z para longe)."""
    M = gun_rot(shot.sw, shot.tl, shot.rl)
    f, up = M @ [1, 0, 0], M @ [0, 1, 0]
    return np.array([f[0], -f[1], f[2]]), np.array([up[0], -up[1], up[2]])


def gun_wireframe(shot, name, frame_w):
    """Linhas 2D (x1,y1,x2,y2) do wireframe extrudado em perspectiva."""
    th, pts = GUNS.get(name, GUNS["Pistola"])
    M, k, foc = gun_rot(shot.sw, shot.tl, shot.rl), shot.sc, frame_w * 1.2

    def prj(p):
        q = M @ p
        z = q[2] * k
        s = foc / max(foc * 0.2, foc + z)
        return shot.x + q[0] * k * s, shot.y - q[1] * k * s

    front = [prj((x, y, th)) for x, y in pts]
    back = [prj((x, y, -th)) for x, y in pts]
    lines = []
    for poly in (front, back):
        lines += [(*poly[i], *poly[(i + 1) % len(poly)]) for i in range(len(poly))]
    lines += [(*front[i], *back[i]) for i in range(len(pts))]
    return lines


def aim_from_drag(dx, dy):
    """Arrastar na tela define a direção do tiro no plano da imagem (varredura 0 ou 180 + inclinação)."""
    left = dx < 0
    return (180.0 if left else 0.0), math.degrees(math.atan2(-dy, -dx if left else dx))


def euler_from_rot(M):
    """Inverso de gun_rot: matriz -> (varredura, inclinação, giro) em graus."""
    t = math.asin(max(-1.0, min(1.0, M[1, 0])))
    r = math.atan2(-M[1, 2], M[1, 1])
    s = math.atan2(-M[2, 0], M[0, 0])
    return math.degrees(s), math.degrees(t), math.degrees(r)


def axis_rot(axis, deg):
    """Rotação em torno de um eixo do MUNDO (x direita, y cima, z para longe)."""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def gun_projector(shot, frame_w):
    """Função ponto da arma (unidades do perfil) -> (x tela, y tela, profundidade)."""
    M, k, foc = gun_rot(shot.sw, shot.tl, shot.rl), shot.sc, frame_w * 1.2

    def prj(p):
        q = M @ np.asarray(p, float)
        z = q[2] * k
        s = foc / max(foc * 0.2, foc + z)
        return shot.x + q[0] * k * s, shot.y - q[1] * k * s, z
    return prj


def gun_mesh(shot, name, frame_w):
    """Faces laterais (perfil dos dois lados), arestas de ligação e eixos locais, prontos para desenhar."""
    th, pts = GUNS.get(name, GUNS["Pistola"])
    prj = gun_projector(shot, frame_w)
    front = [prj((x, y, th)) for x, y in pts]
    back = [prj((x, y, -th)) for x, y in pts]
    L = gun_length(name) * 0.28
    axes = {"x": prj((L, 0, 0)), "y": prj((0, L, 0)), "z": prj((0, 0, L))}
    return front, back, axes


# ---- modelos 3D com volume (peças em caixas) -------------------------------------------------------
def _box(x0, x1, y0, y1, z):
    return [(x0, y0, -z), (x1, y0, -z), (x1, y1, -z), (x0, y1, -z), (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]


def _slant(top_x0, top_x1, top_y, bot_x0, bot_x1, bot_y, z):
    """Caixa inclinada (empunhadura com ângulo): topo e base com x diferentes."""
    return [(bot_x0, bot_y, -z), (bot_x1, bot_y, -z), (top_x1, top_y, -z), (top_x0, top_y, -z),
            (bot_x0, bot_y, z), (bot_x1, bot_y, z), (top_x1, top_y, z), (top_x0, top_y, z)]


# Pistola moderna (proporções de uma polímero 9 mm: 18,6 cm; 1 unidade ≈ 0,66 cm). Boca do cano em (0,0,0).
SOLIDS = {
    "Pistola": [
        _box(-28, 0, -1.5, 3.0, 1.9),                    # ferrolho
        _box(-17, -1, -3.6, -1.5, 1.7),                  # armação / trilho
        _slant(-27.5, -17, -3.6, -30, -20, -15.5, 2.4),  # empunhadura (inclinada para trás)
        _box(-17, -11, -7.2, -3.6, 0.6),                 # guarda-mato
        _box(-1.6, -0.6, 3.0, 3.8, 0.3),                 # massa de mira
        _box(-27.2, -25.6, 3.0, 3.8, 1.0),               # alça de mira
    ],
}
_FACES = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (3, 2, 6, 7), (0, 3, 7, 4), (1, 5, 6, 2)]


def gun_faces(shot, name, frame_w):
    """Faces projetadas do modelo sólido: lista de (pontos [(x,y)], profundidade média, voltada_para_câmera).
    Para armas sem modelo sólido, extruda o perfil (faces laterais + bordas)."""
    prj = gun_projector(shot, frame_w)
    faces = []
    if name in SOLIDS:
        for part in SOLIDS[name]:
            P = [prj(v) for v in part]
            for f in _FACES:
                q = [P[i] for i in f]
                area = sum(q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1] for i in range(4))
                faces.append(([(p[0], p[1]) for p in q], sum(p[2] for p in q) / 4, area < 0))
        return faces
    front, back, _ = gun_mesh(shot, name, frame_w)
    zf, zb = sum(p[2] for p in front) / len(front), sum(p[2] for p in back) / len(back)
    faces.append(([(p[0], p[1]) for p in back], zb, zb < zf))
    faces.append(([(p[0], p[1]) for p in front], zf, zf <= zb))
    return faces
