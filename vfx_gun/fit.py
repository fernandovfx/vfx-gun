"""Encaixe da arma 3D por pontos: o usuário clica 3 ou 4 pontos visíveis da arma na imagem e o solver acha
a pose (varredura, inclinação, giro, escala) que leva os mesmos pontos do modelo até os cliques.

A boca do cano é sempre o 1º ponto e fixa a posição (x, y) do disparo. Os outros pontos definem a rotação e a
escala por mínimos quadrados (Levenberg-Marquardt), partindo de várias poses iniciais para não cair num
mínimo errado (espelhamento da perspectiva)."""
import itertools
import math

import numpy as np

from .model import Shot, gun_projector

# (rótulo para o usuário, ponto no modelo da arma). Unidades do modelo; boca do cano em (0,0,0).
FIT_POINTS = {
    "Pistola": [("Boca do cano", (0, 0, 0)),
                ("Topo da frente do ferrolho", (0, 3.0, 0)),
                ("Traseira do ferrolho (em cima)", (-28, 3.0, 0)),
                ("Base da empunhadura", (-25, -15.5, 0))],
    "Fuzil": [("Boca do cano", (0, 0, 0)),
              ("Topo da mira/alça", (-48, 7.5, 0)),
              ("Fim da coronha", (-100, -1.7, 0)),
              ("Base do punho", (-67.3, -12.5, 0))],
    "Fuzil AK": [("Boca do cano", (0, 0, 0)),
                 ("Massa de mira", (-47.5, 4.2, 0)),
                 ("Fim da coronha", (-100, -1.6, 0)),
                 ("Base do punho", (-68.5, -11, 0))],
    "Submetralhadora": [("Boca do cano", (0, 0, 0)),
                        ("Traseira do corpo (em cima)", (-44, 3.4, 0)),
                        ("Fim da coronha", (-58, -0.6, 0)),
                        ("Base do punho", (-32.5, -12.5, 0))],
    "Revólver": [("Boca do cano", (0, 0, 0)),
                 ("Topo da ponta do cano", (0, 1.3, 0)),
                 ("Traseira do tambor (em cima)", (-19, 3.2, 0)),
                 ("Base da empunhadura", (-28, -12.5, 0))],
    "Escopeta": [("Boca do cano", (0, 0, 0)),
                 ("Traseira da caixa (em cima)", (-62, 2.6, 0)),
                 ("Fim da coronha", (-100, -1, 0)),
                 ("Base do punho", (-68.5, -10, 0))],
}


def fit_points(gun):
    return FIT_POINTS.get(gun, FIT_POINTS["Pistola"])


def _residual(v, x, y, model_pts, obs, frame_w):
    sw, tl, rl, lsc = v
    prj = gun_projector(Shot(0, x, y, sw, tl, rl, math.exp(lsc)), frame_w)
    r = []
    for p, o in zip(model_pts, obs):
        q = prj(p)
        r += [q[0] - o[0], q[1] - o[1]]
    if len(obs) < 3:                      # com 3 pontos há ambiguidade: prefere arma "em pé" (giro perto de 0)
        r.append(((rl + 180) % 360 - 180) / 15.0)
    return np.array(r)


def _lm(v, args, iters=60):
    lam = 1e-2
    r = _residual(v, *args)
    e = r @ r
    for _ in range(iters):
        J = np.empty((r.size, 4))
        for k, h in enumerate((0.05, 0.05, 0.05, 1e-3)):
            dv = np.zeros(4)
            dv[k] = h
            J[:, k] = (_residual(v + dv, *args) - r) / h
        A, g = J.T @ J, J.T @ r
        while True:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -g)
            v2 = v + step
            v2[1] = max(-89.0, min(89.0, v2[1]))
            v2[3] = max(-3.0, min(4.0, v2[3]))                          # escala entre ~0,05 e ~55
            r2 = _residual(v2, *args)
            e2 = r2 @ r2
            if e2 < e:
                v, r, e, lam = v2, r2, e2, lam * 0.3
                break
            lam *= 10
            if lam > 1e8:
                return v, e
        if np.abs(step).max() < 1e-4:
            break
    return v, e


def solve_pose(gun, clicks, frame_w):
    """clicks: lista de (x, y) na ordem de fit_points(gun); a 1ª é a boca do cano. Mínimo 3 pontos.
    Devolve (sw, tl, rl, sc, erro_rms_px)."""
    pts = [p for _, p in fit_points(gun)][:len(clicks)]
    (x, y), obs = clicks[0], clicks[1:]
    model_pts = pts[1:]
    # escala inicial: distância na tela / tamanho no modelo
    d_img = max(math.hypot(o[0] - x, o[1] - y) for o in obs)
    d_mod = max(math.hypot(*p[:2]) for p in model_pts)
    sc0 = max(0.2, d_img / max(d_mod, 1e-6))
    args = (x, y, model_pts, obs, frame_w)
    best = (1e18, None)
    for sw, tl, rl, k in itertools.product(range(0, 360, 30), (-40, 0, 40), (-60, 0, 60), (0.7, 1.4)):
        v, e = _lm(np.array([sw, tl, rl, math.log(sc0 * k)], float), args, iters=25)
        if e < best[0]:
            best = (e, v)
    v, e = _lm(best[1], args, iters=200)
    sw, tl, rl, lsc = v
    norm = lambda a: ((a + 180) % 360) - 180
    r = _residual(v, *args)[: 2 * len(obs)]
    rms = math.sqrt((r @ r) / max(1, len(obs)))
    return norm(sw), max(-89.0, min(89.0, tl)), norm(rl), math.exp(lsc), rms
