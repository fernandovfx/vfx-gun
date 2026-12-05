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
    ("eye_glint", "Reflexo do flash nos olhos", 0.0, 2.0, 0.05, 0.6),  # brilho na córnea (rosto achado sozinho)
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
    # ---- flash ----
    ("flash_len", "Comprimento da pluma", 0.2, 3.0, 0.05, 1.0),
    ("flash_diam", "Diâmetro da pluma", 0.2, 3.0, 0.05, 1.0),      # mais gorda / mais fina, sem mudar o comprimento
    ("disp_amount", "Turbulência (intensidade)", 0.0, 3.0, 0.05, 1.0),
    ("disp_detail", "Turbulência (detalhe fino)", 0.0, 2.0, 0.05, 1.0),
    ("flash_falloff", "Queda de brilho na pluma", 0.0, 1.0, 0.01, 0.33),   # a luz cai da boca para a ponta
    ("energy_temp", "Energia → cor (mais branco)", 0.0, 1.0, 0.01, 0.35),  # onde há mais energia fica mais branco
    ("flash_age", "Idade do flash", 0.0, 1.0, 0.01, 0.3),         # 0 = compacto e fresco, 1 = expandido e esgarçado
    ("age_rand", "Idade aleatória por tiro", 0.0, 1.0, 0.01, 0.2),
    ("bright_rand", "Brilho aleatório por tiro", 0.0, 1.0, 0.01, 0.1),
    ("shape_rand", "Forma aleatória por tiro", 0.0, 1.0, 0.01, 0.4),
    # ---- pétalas ----
    ("petals", "Pétalas (0 = nenhuma)", 0, 8, 1, 0),
    ("petal_len", "Comprimento das pétalas", 0.1, 2.0, 0.05, 0.8),
    ("petal_angle", "Ângulo das pétalas (°)", 10, 110, 1, 75),    # em relação ao cano; 90 = perpendicular
    ("petal_offset", "Recuo das pétalas", -1.0, 1.0, 0.05, -0.2),  # negativo = nascem atrás da boca
    ("petal_bright", "Brilho das pétalas", 0.0, 1.5, 0.01, 0.6),
    ("petal_diam", "Diâmetro das pétalas", 0.2, 3.0, 0.05, 1.0),
    ("barrel_radius", "Raio do cano (origem das pétalas)", 0.0, 2.0, 0.05, 0.3),
    # ---- faíscas e glow ----
    ("spark_spread", "Dispersão das faíscas", 0.1, 3.0, 0.05, 1.0),
    ("spark_bright", "Brilho das faíscas", 0.0, 2.0, 0.05, 1.0),
    ("spark_curl", "Faíscas: trilha curva", 0.0, 1.0, 0.01, 0.0),  # pólvora não queimada mudando de direção
    ("glow_amount", "Glow (quantidade)", 0.0, 3.0, 0.05, 1.0),
    ("glow_size", "Glow (tamanho)", 0.2, 5.0, 0.05, 1.0),
    # ---- saída ----
    ("rolloff", "Highlight rolloff", 0.0, 1.0, 0.01, 0.0),        # suaviza o estouro das altas luzes
    ("mask_tol", "Máscara: folga da profundidade", 0.0, 1.0, 0.01, 0.15),
    # ---- câmera (obturador) ----
    ("shutter_angle", "Ângulo do obturador (°)", 11, 360, 1, 180),   # 180° = metade do quadro exposta
    ("rs_readout", "Leitura do sensor (fração do quadro)", 0.1, 1.0, 0.01, 0.6),  # tempo de cima a baixo
    ("rs_phase", "Posição da faixa (0.5 = na boca)", 0.0, 1.0, 0.01, 0.5),
    ("rs_rand", "Posição aleatória por tiro", 0.0, 1.0, 0.01, 0.3),
    # ---- rajada ----
    ("fire_rate", "Cadência (tiros/s)", 1, 20, 1, 10),
    ("rounds", "Cartuchos na rajada", 1, 60, 1, 10),
]
DEFAULTS = {p[0]: p[5] for p in PARAMS}
DEFAULTS.update(gun="Pistola", smoke_source="auto", show_gun=True, ambient="custom", depth_light=True,
                flash_profile="cabeca", mask_depth=True, comp_space="video", petal_layout="estrela",
                petal_profile="sino", shutter_mode="global", profile_pts=[0.75, 1.0, 0.85, 0.7, 0.55, 0.35], flash_color=None,
                preset="custom")

# Grupos do painel lateral (os parâmetros sem grupo ficam em "Efeito").
PARAM_GROUPS = {
    **{k: "Flash" for k in ("flash_len", "flash_diam", "disp_amount", "disp_detail", "flash_falloff", "energy_temp", "flash_age", "age_rand", "bright_rand",
                            "shape_rand")},
    **{k: "Pétalas" for k in ("petals", "petal_len", "petal_angle", "petal_offset", "petal_bright", "petal_diam",
                              "barrel_radius")},
    **{k: "Faíscas e glow" for k in ("spark_spread", "spark_bright", "spark_curl", "glow_amount", "glow_size")},
    **{k: "Saída" for k in ("rolloff", "mask_tol")},
    **{k: "Rajada" for k in ("fire_rate", "rounds")},
    **{k: "Câmera" for k in ("shutter_angle", "rs_readout", "rs_phase", "rs_rand")},
}
# Escolhas (combos): chave -> (rótulo, grupo, [(valor, texto), ...])
CHOICES = {
    "flash_profile": ("Perfil da pluma", "Flash", [("cabeca", "Cabeça na boca"), ("sino", "Sino"),
                                                    ("retangulo", "Retângulo"), ("serrilhado", "Serrilhado"),
                                                    ("corcovas", "Duas corcovas"), ("meia_lua", "Meia-lua"),
                                                    ("custom", "Curva livre (editor)")]),
    "petal_layout": ("Arranjo das pétalas", "Pétalas", [("estrela", "Estrela (iguais em volta)"),
                                                       ("uma_cima", "Uma para cima"),
                                                       ("duas_lados", "Duas para os lados"),
                                                       ("tres_t", "Três em T"), ("quatro_mais", "Quatro em +"),
                                                       ("quatro_x", "Quatro em X")]),
    "petal_profile": ("Perfil das pétalas", "Pétalas", [("sino", "Sino"), ("cabeca", "Cabeça na base"),
                                                       ("meia_lua", "Meia-lua"), ("retangulo", "Retângulo"),
                                                       ("serrilhado", "Serrilhado")]),
    "shutter_mode": ("Obturador", "Câmera", [("global", "Global (quadro inteiro)"),
                                              ("rolling", "Rolante (CMOS: faixa iluminada)")]),
    "comp_space": ("Composição", "Saída", [("video", "Vídeo (como está)"), ("linear", "Luz linear (mais natural)")]),
}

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
    fit_key: dict = None          # último encaixe por pontos: {"frame": n, "points": [[x, y], ...]}
    track: dict = field(default_factory=dict)   # tracking: {quadro: [[x, y], ...]} (pontos do encaixe)

    def save(self, path):
        with open(path, "w", encoding="utf8") as f:
            json.dump({"params": self.params, "shots": [asdict(s) for s in self.shots], "fit_key": self.fit_key,
                       "track": {str(k): v for k, v in self.track.items()}}, f, indent=1)

    @staticmethod
    def load(path):
        d = json.load(open(path, encoding="utf8"))
        p = Project(dict(DEFAULTS))
        p.params.update(d.get("params", {}))
        p.shots = [Shot(**s) for s in d.get("shots", [])]
        p.fit_key = d.get("fit_key")
        p.track = {int(k): v for k, v in d.get("track", {}).items()}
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
    "Revólver": (2.0, [(0, 1.3), (-11, 1.3), (-11, 3.2), (-19, 3.2), (-20, 2.2), (-26, 2.2), (-29, 0), (-31, -12),
                       (-25, -13), (-22, -4), (-19, -3.4), (-11, -3.4), (-11, -1.3), (0, -1.3)]),
    "Escopeta": (2.4, [(0, 1.4), (-46, 1.4), (-46, 2.6), (-62, 2.6), (-66, 1.8), (-100, 4), (-100, -6), (-96, -7),
                       (-82, -2.6), (-74, -2.6), (-71, -10), (-66, -10), (-67, -2.6), (-62, -2.6), (-62, -1.6), (-48, -1.6),
                       (-48, -4.2), (-26, -4.2), (-26, -1.6), (-4, -1.6), (-4, -0.4), (0, -0.4)]),
    "Fuzil AK": (2.2, [(0, 0.9), (-28, 0.9), (-28, 2.6), (-44, 2.6), (-46, 4.2), (-49, 4.2), (-49, 2.6), (-74, 2.6),
                       (-77, 1.5), (-100, 3.2), (-100, -6.5), (-96, -7.2), (-80, -2.6), (-74, -2.4), (-71, -11), (-66, -11),
                       (-67, -2.4), (-62, -2.4), (-56, -12.5), (-51, -13), (-52, -3.5), (-44, -2), (-28, -2), (-28, -0.9),
                       (0, -0.9)]),
    "Submetralhadora": (2.4, [(0, 1), (-10, 1), (-10, 3.4), (-44, 3.4), (-46, 2), (-58, 2.8), (-58, -4), (-55, -4.4),
                              (-46, -1.5), (-38, -1.5), (-35, -11.5), (-30, -11.5), (-31, -1.8), (-26, -1.8), (-25, -13),
                              (-20, -13), (-21, -1.8), (-10, -1.6), (-10, -0.9), (0, -0.9)]),
    "Fuzil": (2.2, [(0, 1), (-20, 1), (-20, 2.4), (-41, 2.4), (-41, 3.6), (-45, 3.6), (-46, 7.5), (-50, 7.5), (-50, 4),
                    (-60, 4), (-62, 4.8), (-77, 4.8), (-79, 3.4), (-97, 4.6), (-100, 3.8), (-100, -7.2), (-96, -8),
                    (-84, -3.4), (-77, -2.6), (-73, -2.6), (-70, -12.5), (-64.5, -12.5), (-66, -3.2), (-60, -3.2),
                    (-56.5, -12), (-50.5, -11), (-52, -3), (-41, -2.2), (-41, -1), (-20, -1), (-20, -0.8), (0, -0.8)]),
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


# ---- predefinições por arma (calibração própria no motor do VFX Gun) -----------------------------------
# Só o "visual do disparo" (forma, tamanho, pétalas, faíscas, cor, cadência). Luz, opacidade e fumaça ficam
# com o Ambiente (Dia / Noite), que é reaplicado por cima quando estiver selecionado.
WEAPON_PRESETS = {
    "p_9mm": ("Pistola 9 mm", "Pistola", dict(
        scale=1.0, flash_len=0.9, flash_profile="cabeca", bright=0.8, temp=0.4, energy_temp=0.35,
        flash_age=0.3, age_rand=0.25, shape_rand=0.4, petals=0, sparks=8, spark_spread=1.0, glow_amount=1.0,
        fire_rate=4, rounds=3)),
    "p_45": ("Pistola .40 / .45", "Pistola", dict(
        scale=1.25, flash_len=1.0, flash_profile="cabeca", bright=0.9, temp=0.35, energy_temp=0.38,
        flash_age=0.35, age_rand=0.25, shape_rand=0.4, petals=0, sparks=10, spark_spread=1.1, glow_amount=1.1,
        fire_rate=4, rounds=3)),
    "p_50": ("Pistola .50 (tipo Desert Eagle)", "Pistola", dict(
        scale=1.6, flash_len=1.15, flash_profile="sino", bright=1.1, temp=0.3, energy_temp=0.45,
        flash_age=0.4, age_rand=0.3, shape_rand=0.45, petals=0, sparks=14, spark_spread=1.3, glow_amount=1.3,
        fire_rate=2, rounds=2)),
    "p_silenciador": ("Pistola com silenciador", "Pistola", dict(
        scale=0.6, flash_len=0.7, flash_profile="meia_lua", bright=0.55, temp=0.6, energy_temp=0.3,
        flash_age=0.2, age_rand=0.2, shape_rand=0.3, petals=0, sparks=0, glow_amount=0.4,
        fire_rate=4, rounds=3)),
    "f_ak": ("Fuzil AK-47 / 7,62×39", "Fuzil AK", dict(
        scale=1.5, flash_len=1.8, flash_profile="cabeca", bright=1.1, temp=0.35, energy_temp=0.4,
        flash_age=0.35, age_rand=0.3, shape_rand=0.45, petals=0, sparks=12, spark_spread=1.0, glow_amount=1.2,
        fire_rate=10, rounds=10)),
    "f_ar15": ("Fuzil AR-15 / M4 (quebra-chamas)", "Fuzil", dict(
        scale=1.3, flash_len=1.4, flash_profile="serrilhado", bright=1.0, temp=0.4, energy_temp=0.4,
        flash_age=0.3, age_rand=0.3, shape_rand=0.4, petals=5, petal_len=0.9, petal_angle=80,
        petal_offset=-0.25, petal_bright=0.8, sparks=10, spark_spread=0.9, glow_amount=1.1,
        fire_rate=12, rounds=10)),
    "f_762": ("Fuzil 7,62 de batalha (tipo FAL)", "Fuzil", dict(
        scale=1.7, flash_len=1.6, flash_profile="cabeca", bright=1.2, temp=0.32, energy_temp=0.45,
        flash_age=0.4, age_rand=0.3, shape_rand=0.45, petals=6, petal_len=0.75, petal_angle=70,
        petal_offset=-0.2, petal_bright=0.65, sparks=16, spark_spread=1.2, glow_amount=1.3,
        fire_rate=10, rounds=8)),
    "e_12": ("Escopeta calibre 12", "Escopeta", dict(
        scale=1.8, flash_len=1.3, flash_diam=1.6, flash_profile="corcovas", bright=1.0, temp=0.4, energy_temp=0.55,
        flash_age=0.55, age_rand=0.3, shape_rand=1.0, disp_amount=2.2, disp_detail=1.8, petals=0, sparks=28,
        spark_spread=1.3, spark_bright=0.6, spark_curl=0.5, flash_falloff=0.7, glow_amount=1.0,
        fire_rate=1, rounds=1)),
    "p_rev": ("Revólver .38 / .357", "Revólver", dict(
        scale=1.3, flash_len=1.1, flash_diam=1.2, flash_profile="sino", bright=1.0, temp=0.35, energy_temp=0.4,
        flash_age=0.4, age_rand=0.3, shape_rand=0.5, petals=2, petal_layout="duas_lados", petal_len=0.5,
        petal_angle=95, petal_offset=-0.9, petal_bright=0.45, petal_diam=0.8, sparks=12, spark_curl=0.2,
        glow_amount=1.1, fire_rate=2, rounds=1)),
    "f_smg": ("Submetralhadora (tipo MP5 / Uzi)", "Submetralhadora", dict(
        scale=1.0, flash_len=1.0, flash_profile="sino", bright=0.8, temp=0.42, energy_temp=0.35,
        flash_age=0.25, age_rand=0.3, shape_rand=0.4, petals=0, sparks=6, spark_spread=0.9, glow_amount=0.9,
        fire_rate=14, rounds=20)),
}
# chaves que pertencem ao Ambiente (luz/fumaça); reaplicadas por cima da predefinição da arma
AMBIENT_ENV_KEYS = ("flash_opacity", "flash_tail", "light", "light_size", "light_add", "smoke_opacity",
                    "smoke_frames", "smoke_size", "smoke_tone", "smoke_turb", "smoke_warm", "heat")
AMBIENT_LOOK_SCALE = {"day": dict(scale=0.75, bright=0.6, sparks=0.3), "night": dict(scale=1.1, bright=1.3, sparks=1.0)}
