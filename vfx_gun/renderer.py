"""Renderização do disparo (NumPy / OpenCV).

Ciclo de cada disparo (1 clique = ciclo inteiro), em quadros a partir do quadro do tiro t:
  * flash, luz e faíscas: t = 100%, t+1 = 15% (faíscas em movimento), t+2 = só as últimas faíscas;
  * fumaça persistente de t até t+N: nasce iluminada pela cor quente do disparo, desacelera na direção do
    tiro (arrasto), expande, sobe (ascensão térmica), ganha turbulência e dissipa até zero.
    Usa fumaça REAL (elemento filmado) quando há um do ângulo da arma; senão, fumaça procedural suave;
  * deslocamento de ar (calor): tremulação fina à frente da boca nos quadros seguintes.
Saídas por quadro: camada RGBA pré-multiplicada (flash + faíscas + fumaça), mapa de luz e mapa de calor.
"""
import math

import cv2
import numpy as np

from . import elements as el_mod
from . import eyes as eyes_mod
from .model import gun_basis, gun_length
from .noise import fbm, smoothstep

FLASH_K = {0: 1.0, 1: 0.15}            # intensidade do flash/luz por idade (t+1 vem de params['flash_tail'])
SPARK_K = {0: 1.0, 1: 0.65, 2: 0.25}


def _mix(a, b, t):
    return [a[i] + (b[i] - a[i]) * t for i in range(3)]


class Renderer:
    def __init__(self, project, library, width, height, depth=None):
        """depth: função quadro -> mapa de profundidade (0 perto, 1 longe) ou None."""
        self.prj, self.lib, self.W, self.H = project, library, width, height
        self.depth = depth
        self._n = 0

    # ---------------------------------------------------------------------------------------------
    @property
    def P(self):
        return self.prj.params

    def colors(self):
        fc = self.P.get("flash_color")
        if fc:                                             # cor base escolhida no seletor
            flash = np.array(fc, np.float32) / 255.0
            core = flash + (np.ones(3, np.float32) - flash) * 0.75
            return flash.astype(np.float32), core.astype(np.float32)
        t = self.P["temp"]
        flash = _mix([1.0, 0.42, 0.16], [1.0, 0.82, 0.5], t)       # laranja profundo -> amarelo
        core = _mix([1.0, 0.82, 0.69], [1.0, 0.97, 0.9], t)
        return np.array(flash, np.float32), np.array(core, np.float32)

    def geom(self, shot):
        F, Up = gun_basis(shot)
        a = math.atan2(F[1], F[0])
        l2 = math.hypot(F[0], F[1])
        gl = gun_length(self.P["gun"]) * shot.sc * self.P["scale"]           # comprimento da arma na tela (px)
        return F, Up, a, l2, abs(F[2]), gl

    def active(self, n):
        """Disparos que afetam o quadro n, com a idade (n - quadro do tiro)."""
        N = int(self.P["smoke_frames"])
        out = []
        for i, s in enumerate(sorted(self.prj.shots, key=lambda s: s.frame)):
            age = n - s.frame
            if 0 <= age <= max(N, 4):
                out.append((i, s, age))
        return out

    # ---------------------------------------------------------------------------------------------
    def frame_layers(self, n):
        """Camadas do quadro n: rgba (pré-mult.), luz (HxWx3 ou None), calor ((dx,dy) ou None)."""
        H, W = self.H, self.W
        self._n = n
        rgba = np.zeros((H, W, 4), np.float32)
        light, heat = None, None
        for idx, s, age in self.active(n):
            self._smoke(rgba, idx, s, age)
            if self.P.get("shutter_mode", "global") == "rolling" and age in (0, 1):
                m = self._rs_mask(idx, age, s)                  # obturador rolante: só as linhas expostas no instante
                if m is not None:
                    tmp = np.zeros_like(rgba)
                    self._flash(tmp, idx, s, 1.0)
                    tmp *= m[:, None, None]
                    rgba[..., :3] = rgba[..., :3] * (1 - tmp[..., 3:4]) + tmp[..., :3]
                    rgba[..., 3:4] = rgba[..., 3:4] + tmp[..., 3:4] * (1 - rgba[..., 3:4])
                    lt = self._light(None, s, 1.0)
                    if lt is not None:
                        lt = lt * m[:, None, None]
                        light = lt if light is None else light + lt
            else:
                fk = 1.0 if age == 0 else (self.P.get("flash_tail", 0.15) if age == 1 else 0.0)
                if fk > 0:
                    self._flash(rgba, idx, s, fk)
                    light = self._light(light, s, fk)
            if age in SPARK_K:
                self._sparks(rgba, idx, s, age)
            if 1 <= age <= 4 and self.P["heat"] > 0:
                heat = self._heat(heat, idx, s, age)
        rgba = np.clip(rgba, 0, 1)
        occ = self._occlusion(n)
        if occ is not None:                                  # o efeito fica ATRÁS do que está na frente da arma
            rgba *= (1 - occ)[..., None]
        return rgba, light, heat

    def _eye_glints(self, img, src, n):
        """Reflexo do flash na córnea: ponto pequeno e suave, deslocado da pupila na direção da boca do cano
        (o reflexo fica do lado da fonte de luz), na cor do flash. Só nos quadros em que o flash existe."""
        P = self.P
        gk = P.get("eye_glint", 0.6)
        if gk <= 0 or not eyes_mod.available():
            return img
        hits = []
        for idx, s, age in self.active(n):
            if age == 0:
                k = 1.0
            elif age == 1:
                k = 1.0 if P.get("shutter_mode", "global") == "rolling" else P.get("flash_tail", 0.15)
            else:
                continue
            hits.append((idx, s, age, k))
        if not hits:
            return img
        eyes = eyes_mod.find_eyes(src, key=n)
        if not eyes:
            return img
        flash_c, core_c = self.colors()
        col = core_c * 0.7 + flash_c * 0.3
        out = img.copy()
        for idx, s, age, k in hits:
            m = self._rs_mask(idx, age, s) if P.get("shutter_mode", "global") == "rolling" else None
            for ex, ey, dist in eyes:
                kk = k * (float(m[int(np.clip(ey, 0, self.H - 1))]) if m is not None else (1.0 if age == 0 else 1.0))
                if kk <= 0.01:
                    continue
                re = max(1.5, dist * 0.16)                         # raio aproximado da íris
                vx, vy = s.x - ex, s.y - ey
                vn = math.hypot(vx, vy) or 1.0
                gx, gy = ex + vx / vn * re * 0.35, ey + vy / vn * re * 0.35
                rad = max(0.8, re * 0.16)
                x0, x1 = int(max(0, gx - rad * 4)), int(min(self.W, gx + rad * 4 + 1))
                y0, y1 = int(max(0, gy - rad * 4)), int(min(self.H, gy + rad * 4 + 1))
                if x1 <= x0 or y1 <= y0:
                    continue
                yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                g = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * rad * rad))
                amt = (g * gk * kk * min(1.5, 0.4 + P["light"]))[..., None] * col
                reg = out[y0:y1, x0:x1]
                out[y0:y1, x0:x1] = 1 - (1 - reg) * (1 - np.clip(amt, 0, 1))   # screen
        return out

    def _rs_mask(self, idx, age, s):
        """Obturador rolante (CMOS): cada linha y é exposta de y*leitura até y*leitura + exposição (em frações
        do quadro). O flash é quase instantâneo, então só as linhas expostas naquele instante o registram:
        aparece uma FAIXA iluminada. Se o disparo cai no fim do quadro, a sobra aparece no topo do seguinte."""
        P = self.P
        r = max(0.05, P.get("rs_readout", 0.6))
        E = P.get("shutter_angle", 180) / 360.0
        rng = np.random.default_rng(int(P["seed"]) * 613 + idx * 389)
        ph = P.get("rs_phase", 0.5) + (rng.random() - 0.5) * 2 * P.get("rs_rand", 0.7) * 0.5
        ym = float(np.clip(s.y / self.H, 0, 1))                 # 0.5 = faixa centrada na linha da boca do cano
        tf = ym * r + E * 0.5 + (ph - 0.5) * (r + E)             # instante do disparo, relativo ao quadro t
        off = tf - age                                           # no quadro t+1 o instante "anda" 1 quadro
        y = (np.arange(self.H, dtype=np.float32) + 0.5) / self.H
        start = y * r
        dur = 0.04                                               # flash ~1-2 ms + borda suave
        m = smoothstep(start - dur, start + dur, off) * (1 - smoothstep(start + E - dur, start + E + dur, off))
        return m.astype(np.float32) if m.max() > 0.01 else None

    def _muzzle_depth(self, D, s):
        """Profundidade da superfície da arma em volta da boca do cano (mapa normalizado)."""
        h, w = D.shape
        mx, my = s.x * w / self.W, s.y * h / self.H
        r = max(2, int(w * 0.012))
        x0, x1 = int(max(0, mx - r)), int(min(w, mx + r + 1))
        y0, y1 = int(max(0, my - r)), int(min(h, my + r + 1))
        return float(D[y0:y1, x0:x1].min()) if x1 > x0 and y1 > y0 else None

    def _occlusion(self, n):
        """Máscara automática pela profundidade: o que está mais perto da câmera que a boca do cano tapa o
        flash, as faíscas e a fumaça (mão, outra pessoa, um poste passando na frente). Sem rotoscopia."""
        P = self.P
        if not (self.depth and P.get("mask_depth", True)):
            return None
        act = self.active(n)
        D = self.depth(n) if act else None
        if D is None:
            return None
        Zm = self._muzzle_depth(D, act[0][1])
        if not Zm:
            return None
        tol = P.get("mask_tol", 0.15)
        Dn = cv2.resize(D, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        lim = Zm * (1 - tol)
        occ = np.clip((lim - Dn) / max(Zm * 0.08, 1e-6), 0, 1).astype(np.float32)
        return cv2.GaussianBlur(occ, (0, 0), max(1.0, self.W * 0.0015)) if occ.any() else None

    def composite(self, src, n):
        """src: RGB float32 0..1. Devolve o quadro composto."""
        rgba, light, heat = self.frame_layers(n)
        lin = self.P.get("comp_space", "video") == "linear"
        img = src
        if heat is not None:
            dx, dy = heat
            mx, my = np.meshgrid(np.arange(self.W, dtype=np.float32), np.arange(self.H, dtype=np.float32))
            img = cv2.remap(img, mx + dx, my + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if light is not None:
            src0 = img
            img = np.minimum(1.0, img * (1.0 + light * 2.0))                 # ilumina o que existe
            la = self.P.get("light_add", 0.0)
            if la > 0:
                # Reiluminação: num ambiente escuro multiplicar não acende nada (preto x luz = preto).
                # Estima a cor/textura da superfície (albedo) normalizando a imagem pela luz ambiente local
                # e SOMA a luz do disparo sobre ela: mão, arma e rosto acendem com a própria textura.
                lum = src0 @ np.array([0.299, 0.587, 0.114], np.float32)
                amb = cv2.GaussianBlur(lum, (0, 0), max(2.0, self.W * 0.015))
                albedo = np.clip(src0 / np.maximum(amb, 0.015)[..., None] * 0.35, 0, 1)
                albedo = albedo * 0.85 + 0.15 * 0.35                         # nunca preto absoluto
                img = img + light * albedo * la * 3.0
                img = np.minimum(img, 1.0)
        img = self._eye_glints(img, src, n)
        a = rgba[..., 3:4]
        if lin:                                    # mistura em luz linear: estouro e halo mais naturais
            img_l = np.power(np.clip(img, 0, 1), 2.2)
            fx = np.power(np.clip(rgba[..., :3], 0, None), 2.2)            # fogo = emissão: soma em linear
            out = np.power(np.clip(img_l * (1 - a * 0.85) + fx * 1.3, 0, None), 1 / 2.2)
        else:
            out = img * (1 - a) + rgba[..., :3]
        ro = self.P.get("rolloff", 0.0)
        if ro > 0:                                 # highlight rolloff: comprime as altas luzes em vez de estourar
            k = 1 - 0.6 * ro
            hi = out > k
            out = np.where(hi, k + (1 - k) * (1 - np.exp(-(out - k) / (1 - k))), out)   # ombro suave até 1
        return np.clip(out, 0, 1)

    # ---- flash ---------------------------------------------------------------------------------
    def _shot_vars(self, idx):
        """Variação por tiro (mesma semente = mesmo resultado): brilho, forma e idade."""
        P = self.P
        r = np.random.default_rng(int(P["seed"]) * 4241 + idx * 977).random(4)
        bright = 1 + (r[0] - 0.5) * 2 * P.get("bright_rand", 0.1)
        shape = 1 + (r[1] - 0.5) * 2 * 0.4 * P.get("shape_rand", 0.4)
        shape2 = 1 + (r[2] - 0.5) * 2 * 0.4 * P.get("shape_rand", 0.4)
        age = float(np.clip(P.get("flash_age", 0.3) + (r[3] - 0.5) * 2 * P.get("age_rand", 0.2), 0, 1))
        return max(0.05, bright), shape, shape2, age

    def _profile(self, name, t, hb):
        """Largura relativa da pluma ao longo do comprimento (t = 0 na boca, 1 na ponta)."""
        if name == "custom":                               # curva livre do editor (pontos igualmente espaçados)
            pts = np.asarray(self.P.get("profile_pts") or [0.75, 1.0, 0.85, 0.7, 0.55, 0.35], np.float32)
            return np.interp(np.clip(t, 0, 1), np.linspace(0, 1, len(pts)), pts).astype(np.float32)
        if name == "sino":
            return 0.45 + 0.55 * np.sin(np.pi * np.clip(t, 0, 1)) ** 0.8
        if name == "retangulo":
            return np.full_like(t, 0.85)
        if name == "serrilhado":
            return 0.62 + 0.3 * np.abs(np.sin(t * np.pi * 4))
        if name == "corcovas":
            return 0.5 + 0.45 * (np.exp(-((t - 0.25) / 0.13) ** 2) + np.exp(-((t - 0.72) / 0.13) ** 2))
        if name == "meia_lua":
            return 1.0 - 0.75 * np.clip(t, 0, 1) ** 0.7
        return (0.72 + 0.3 * np.exp(-hb * hb)) * (1 - 0.35 * t * 0.7)        # "cabeca" (padrão)

    def _lobe(self, rgba, ox, oy, dxr, dyr, L, R0, S, facing, k, profile, seed, age):
        """Uma pluma de fogo volumétrica partindo de (ox, oy) na direção (dxr, dyr) da tela."""
        P = self.P
        reach = int(max(L + S, S * 1.5) * 1.3 + R0)
        x0, x1 = max(0, int(ox) - reach), min(self.W, int(ox) + reach)
        y0, y1 = max(0, int(oy) - reach), min(self.H, int(oy) + reach)
        if x1 <= x0 or y1 <= y0 or k <= 0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        px, py = xx - ox, yy - oy
        fq, amp = 3 / S, 0.5 * S * 0.38 * (1 + age * 1.5) * P.get("disp_amount", 1.0)   # idade e intensidade
        u0, v0 = px * dxr + py * dyr, -px * dyr + py * dxr
        nu, nv = u0 * fq * 0.55, v0 * fq
        wu = (fbm(nu, nv, seed) - 0.5) * amp * 1.4
        wv = (fbm(nu + 7.1, nv + 2.9, seed + 3) - 0.5) * amp * 2
        u = u0 + wu - S * 0.2 * (L / max(S * 2.4, 1e-3))
        v = v0 + wv
        t = np.clip(u / max(L, 1e-3), 0, 1)
        hb = (t - 0.06) / 0.16
        R = R0 * self._profile(profile, t, hb)
        cu = np.where(u < 0, u * (2.2 - 1.2 * facing), 0)
        dist = np.sqrt(cu * cu + v * v) / np.maximum(R, 1e-3)
        d = smoothstep(1.2, 0.25 - 0.15 * age, dist) * (1 - smoothstep(0.35, 1.05, t) * 0.65) \
            * smoothstep(L + R0 * 1.5, L - R0 * 0.5, u)
        d *= ((u > -R0 * 1.2) & (u < L + R0 * 2) & (np.abs(v) < R0 * 2.2))
        sN = fbm(u0 * fq * 0.3, v0 * fq * 1.8, seed + 9)
        st2 = 0.6 * (0.4 + 0.6 * t) * (1 + age)
        d *= np.clip(1 - st2 * 0.6 + st2 * 1.2 * sN, 0, None)
        dd = P.get("disp_detail", 1.0)                                    # detalhe fino da turbulência
        d *= (1 - 0.28 * dd) + 0.56 * dd * fbm(u0 * fq * 2.6, v0 * fq * 2.6, seed + 33)
        d = np.maximum(0, d - 0.035) * k * P["bright"] * (1 - 0.45 * age)    # mais velho = menos energia
        flash_c, core_c = self.colors()
        expo = 2.5 + 0.15 * 6
        I = d * np.sqrt(d) * expo * (1 - t * P.get("flash_falloff", 0.33))
        w = np.clip(0.25 + P.get("energy_temp", 0.35) * (I / expo - 0.4), 0, 1)[..., None]
        e = flash_c + (core_c - flash_c) * w
        tail = flash_c * np.array([1, 0.8, 0.6], np.float32)
        e = e + (tail - e) * np.clip(t + age * 0.4, 0, 1)[..., None]          # velho = mais laranja/escuro
        rgb = 1 - np.exp(-I[..., None] * e)
        alpha = rgb.max(axis=2, keepdims=True)
        fo = P.get("flash_opacity", 1.0)                                  # dia: flash translúcido (sol ofusca)
        rgb, alpha = rgb * fo, alpha * fo
        layer = np.dstack([rgb, alpha]).astype(np.float32)
        ga = P.get("glow_amount", 1.0)
        region = rgba[y0:y1, x0:x1]
        if ga > 0:                                                       # glow óptico suave
            glow = cv2.GaussianBlur(layer, (0, 0), max(1.0, S * 0.45 * P.get("glow_size", 1.0))) * 0.55 * ga
            region[..., :3] += glow[..., :3]
            region[..., 3:4] = np.maximum(region[..., 3:4], glow[..., 3:4])
        region[..., :3] += rgb * (1 - region[..., 3:4])
        region[..., 3:4] = np.maximum(region[..., 3:4], alpha)

    def _flash(self, rgba, idx, s, k):
        P = self.P
        F, Up, a, l2, facing, gl = self.geom(s)
        bright, shp, shp2, age = self._shot_vars(idx)
        rng = np.random.default_rng(int(P["seed"]) * 1009 + idx * 7919)
        S = 30 * P["scale"] * (s.sc / 3) * (0.85 + rng.random() * 0.3) * shp2 * (1 + age * 0.5)
        L = max(S * 2.4 * l2, S * 0.5 * (1 + facing * 0.5) * 1.6 * facing) * P.get("flash_len", 1.0) * shp \
            * (1 + age * 0.3)
        R0 = S * 0.5 * (1 + facing * 0.5) * P.get("flash_diam", 1.0)
        dxr, dyr = (F[0] / l2, F[1] / l2) if l2 > 1e-3 else (math.cos(a), math.sin(a))
        seed = int(P["seed"]) * 31 + idx * 101 + 1
        self._lobe(rgba, s.x, s.y, dxr, dyr, L, R0, S, facing, k * bright, P.get("flash_profile", "cabeca"),
                   seed, age)
        # pétalas: jatos laterais (quebra-chamas / freio de boca), em volta do cano, girando com a arma
        n = int(P.get("petals", 0))
        if n > 0:
            from .model import gun_rot
            M = gun_rot(s.sw, s.tl, s.rl)
            pa = math.radians(P.get("petal_angle", 75))
            off = P.get("petal_offset", -0.2) * S
            ox, oy = s.x + dxr * off * l2, s.y + dyr * off * l2
            layout = P.get("petal_layout", "estrela")
            fixed = {"uma_cima": [0], "duas_lados": [90, 270], "tres_t": [0, 90, 270], "quatro_mais": [0, 90, 180, 270],
                     "quatro_x": [45, 135, 225, 315]}.get(layout)
            phis = [math.radians(v) for v in fixed] if fixed else [2 * math.pi * i / n + math.pi / n for i in range(n)]
            br = P.get("barrel_radius", 0.3) * S * 0.25
            for i, phi in enumerate(phis):
                d3 = M @ np.array([math.cos(pa), math.sin(pa) * math.cos(phi), math.sin(pa) * math.sin(phi)])
                r3 = M @ np.array([0.0, math.cos(phi), math.sin(phi)])        # saída radial em volta do cano
                sx, sy, sz = d3[0], -d3[1], d3[2]
                lp = math.hypot(sx, sy)
                if lp < 0.08:
                    continue                                             # pétala apontando para a câmera
                Lp = S * 1.7 * P.get("petal_len", 0.8) * lp
                Sp = S * 0.45 * P.get("petal_diam", 1.0)
                self._lobe(rgba, ox + r3[0] * br, oy - r3[1] * br, sx / lp, sy / lp, Lp, Sp * 0.5, Sp, abs(sz),
                           k * bright * P.get("petal_bright", 0.6), P.get("petal_profile", "sino"),
                           seed + 17 * (i + 1), age)

    # ---- faíscas (partículas com motion blur) --------------------------------------------------
    def _sparks(self, rgba, idx, s, age):
        P = self.P
        count = int(P["sparks"])
        if count <= 0:
            return
        F, Up, a, l2, facing, gl = self.geom(s)
        rng = np.random.default_rng(int(P["seed"]) * 2003 + idx * 13)
        flash_c, core_c = self.colors()
        layer = np.zeros((self.H, self.W, 3), np.float32)
        curl = P.get("spark_curl", 0.0)
        spread = (0.35 + facing * 0.9) * P.get("spark_spread", 1.0)   # de frente as faíscas se abrem em leque
        for _ in range(count):
            ang = a + rng.normal(0, spread)
            spd = gl * (0.08 + rng.random() * 0.22) * max(0.4, l2 + facing * 0.6)
            start = gl * 0.04 + rng.random() * gl * 0.08
            # motion blur de obturador 180°: a faísca percorre meio quadro durante a exposição -> rastro
            # com cauda que esmaece e cabeça mais quente; nunca um ponto nítido.
            d0 = start + spd * age
            d1 = d0 + spd * 0.5 * (0.8 + rng.random() * 0.4) * (1 + curl * 0.5)   # trilha curva = rastro um pouco mais longo
            ph, fr = rng.random() * 6.28, 2.0 + rng.random() * 4.0
            c = (core_c * 0.6 + flash_c * 0.4) * SPARK_K[age] * (0.55 + rng.random() * 0.45) * P.get("spark_bright", 1.0)
            segs = 8
            for j in range(segs):
                ta, tb = j / segs, (j + 1) / segs
                da, db = d0 + (d1 - d0) * ta, d0 + (d1 - d0) * tb
                ga, gb = 0.5 * (age + ta) ** 2, 0.5 * (age + tb) ** 2          # gravidade leve
                pa = (s.x + math.cos(ang) * da, s.y + math.sin(ang) * da + ga)
                pb = (s.x + math.cos(ang) * db, s.y + math.sin(ang) * db + gb)
                if curl > 0:                                   # trilha curva: desvio lateral que oscila no tempo
                    oa = curl * spd * 0.22 * math.sin(ph + (age + ta) * fr) * (age + ta + 0.3)
                    ob = curl * spd * 0.22 * math.sin(ph + (age + tb) * fr) * (age + tb + 0.3)
                    pxv, pyv = -math.sin(ang), math.cos(ang)
                    pa = (pa[0] + pxv * oa, pa[1] + pyv * oa)
                    pb = (pb[0] + pxv * ob, pb[1] + pyv * ob)
                w = (0.25 + 0.75 * tb) ** 1.5                                   # cauda fraca -> cabeça forte
                cv2.line(layer, (int(pa[0] * 4), int(pa[1] * 4)), (int(pb[0] * 4), int(pb[1] * 4)),
                         (c * w).tolist(), 1, cv2.LINE_AA, shift=2)
        sig = max(0.6, gl * 0.004)
        layer = cv2.GaussianBlur(layer, (0, 0), sig) * 1.6 + cv2.GaussianBlur(layer, (0, 0), sig * 3) * 0.5
        rgba[..., :3] += layer
        rgba[..., 3] = np.maximum(rgba[..., 3], np.clip(layer.max(axis=2), 0, 1))

    # ---- fumaça ----------------------------------------------------------------------------------
    def _smoke(self, rgba, idx, s, age):
        P = self.P
        N = max(4, int(P["smoke_frames"]))
        if P["smoke_opacity"] <= 0 or age > N:
            return
        F, Up, a, l2, facing, gl = self.geom(s)
        st = age / N
        flash_c, _ = self.colors()
        wk = P.get("smoke_warm", 0.85)
        warm = {0: 1.0, 1: 0.4}.get(age, 0.0) * wk            # nasce iluminada pela cor quente do disparo
        tone = P.get("smoke_tone", 0.5)                       # 0 escura · 0.5 cinza · 1 cinza-claro azulado
        base = (np.array(_mix([0.3, 0.3, 0.32], [1, 1, 1], tone * 2) if tone < 0.5 else
                         _mix([1, 1, 1], [1.12, 1.18, 1.3], tone * 2 - 1), np.float32))
        tint = base + (flash_c * 1.15 - base) * warm
        el = el_mod.pick(self.lib, facing, P.get("smoke_source", "auto"))
        if el is not None:
            self._smoke_element(rgba, el, idx, s, age, N, tint)
        else:
            self._smoke_procedural(rgba, idx, s, age, N, tint)

    def _drift(self, s, age, N):
        """Arrasto (desacelera na direção do tiro) + ascensão térmica."""
        F, Up, a, l2, facing, gl = self.geom(s)
        D = gl * 0.45 * P_smoke(self.P) * (1 - math.exp(-age / 5.0)) * max(0.25, l2)
        rise = gl * 0.35 * (age / N) * P_smoke(self.P)
        return math.cos(a) * D, math.sin(a) * D - rise

    def _smoke_element(self, rgba, el, idx, s, age, N, tint):
        P = self.P
        F, Up, a, l2, facing, gl = self.geom(s)
        rng = np.random.default_rng(int(P["seed"]) * 7331 + idx * 99)
        flip = -1 if rng.random() < 0.5 else 1
        rot_j, size_j, skip = (rng.random() - 0.5) * 0.5, 0.85 + rng.random() * 0.3, int(rng.random() * 3)
        nf = len(el.frames)
        i = min(nf - 1, skip + int(age / N * (nf - skip)))
        img = el.frames[i]
        m = el.meta
        k = gl / m["gun_len_px"] * size_j * P["smoke_size"]
        ox, oy = self._drift(s, age, N)
        ax, ay = m["anchor"]
        # matriz: tela <- (translada boca) · (rot/escala) · (−âncora)
        if el.angle == "front":
            ca, sa = math.cos(a), math.sin(a)
            stretch = 1 + 0.5 * l2
            # estica na direção do cano (diagonal), depois gira/espelha o elemento
            Rm = np.array([[ca, -sa], [sa, ca]]) @ np.diag([stretch, 1]) @ np.array([[ca, sa], [-sa, ca]])
            cr, sr = math.cos(rot_j), math.sin(rot_j)
            A = Rm @ np.array([[cr, -sr], [sr, cr]]) @ np.diag([k * flip, k])
            off = (math.cos(a) * gl * 0.25 * l2, math.sin(a) * gl * 0.25 * l2)
        else:
            ca, sa = math.cos(a), math.sin(a)
            flip_y = -1 if ca < 0 else 1
            A = np.array([[ca, -sa], [sa, ca]]) @ np.diag([k * max(0.5, l2), k * flip_y])
            off = (0.0, 0.0)
        t = np.array([s.x + ox + off[0], s.y + oy + off[1]]) - A @ np.array([ax, ay])
        M = np.hstack([A, t[:, None]]).astype(np.float32)
        warped = cv2.warpAffine(img, M, (self.W, self.H), flags=cv2.INTER_LINEAR, borderValue=0)
        turb = P.get("smoke_turb", 0.5)
        if turb < 0.5:                                        # pouca turbulência: suaviza os redemoinhos
            sig = (0.5 - turb) * 2 * max(1.0, gl * 0.02)
            warped = cv2.GaussianBlur(warped, (0, 0), sig)
        fade = min(1.0, (1 - age / N) / 0.4)
        op = min(1.0, P["smoke_opacity"] * fade * _birth(age, P))
        warped[..., :3] *= tint
        warped *= op
        rgba[..., :3] = rgba[..., :3] * (1 - warped[..., 3:4]) + warped[..., :3]
        rgba[..., 3:4] = rgba[..., 3:4] + warped[..., 3:4] * (1 - rgba[..., 3:4])

    def _smoke_procedural(self, rgba, idx, s, age, N, tint):
        P = self.P
        F, Up, a, l2, facing, gl = self.geom(s)
        gl = gl * P["smoke_size"]
        st = age / N
        ox, oy = self._drift(s, age, N)
        cx, cy = s.x + ox, s.y + oy
        r0 = gl * (0.25 + 0.55 * math.sqrt(st))             # expande
        reach = int(r0 * 2.8)
        x0, x1 = max(0, int(cx) - reach), min(self.W, int(cx) + reach)
        y0, y1 = max(0, int(cy) - reach), min(self.H, int(cy) + reach)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx, dy = xx - cx, yy - cy
        # corpo alongado na direção do tiro, abrindo para os lados com a idade
        ca, sa = math.cos(a), math.sin(a)
        u, v = dx * ca + dy * sa, -dx * sa + dy * ca
        g = np.exp(-((u / (r0 * (1 + 0.6 * l2))) ** 2 + (v / r0) ** 2))
        seed = int(P["seed"]) * 17 + idx * 7
        sq = 3.0 / gl
        X, Y = dx * sq + age * 0.05, dy * sq - age * 0.07            # turbulência que evolui
        tw = 4.8 * P.get("smoke_turb", 0.5)
        wx = fbm(X * 0.55, Y * 0.55, seed + 41) * tw
        wy = fbm(X * 0.55 + 3.7, Y * 0.55, seed + 43) * tw
        nn = fbm(X + wx, Y + wy, seed + 21)
        dens = g * smoothstep(0.25 + 0.3 * st, 0.75 + 0.2 * st, nn)
        op = min(1.0, P["smoke_opacity"] * (1 - st) ** 1.2 * _birth(age, P))
        alpha = np.clip(dens * op, 0, 0.9)[..., None]
        shade = (0.78 + 0.18 * nn)[..., None]
        rgb = np.clip(shade * 0.85 * tint[None, None, :], 0, 1) * alpha
        region = rgba[y0:y1, x0:x1]
        region[..., :3] = region[..., :3] * (1 - alpha) + rgb
        region[..., 3:4] = region[..., 3:4] + alpha * (1 - region[..., 3:4])

    # ---- luz interativa e calor --------------------------------------------------------------
    def _light(self, light, s, k):
        P = self.P
        if P["light"] <= 0:
            return light
        F, Up, a, l2, facing, gl = self.geom(s)
        flash_c, _ = self.colors()
        D = self.depth(self._n) if (self.depth and P.get("depth_light", True)) else None
        if D is not None:
            m = self._light_3d(s, k, D, F, gl)
            add = m[..., None] * flash_c
            return add if light is None else light + add
        cx, cy = s.x, s.y                                   # fonte na boca: banha arma, mão e rosto ao redor
        R = max(8.0, P["light_size"] * gl)                  # alcance relativo ao tamanho da arma, não do quadro
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        r2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (R * R)
        m = (np.exp(-r2 * 3.0) * 0.75 + np.exp(-r2 * 1.0) * 0.25) * (r2 < 4.0) * min(1.0, k * P["light"])
        add = m[..., None] * flash_c
        return add if light is None else light + add

    def _light_3d(self, s, k, D, F, gl):
        """Luz pontual na boca do cano, iluminando a cena reconstruída em 3D pelo mapa de profundidade:
        difusa (Lambert pelas normais), queda com a distância 3D e sombra por oclusão (ray march na tela)."""
        P = self.P
        w2 = min(480, self.W)
        h2 = max(2, int(round(self.H * w2 / self.W)))
        sc = w2 / self.W
        Dn = cv2.resize(D, (w2, h2), interpolation=cv2.INTER_AREA)
        Z = np.maximum(Dn, 1e-3).astype(np.float32)                    # profundidade em escala relativa real
        Zs = cv2.GaussianBlur(Z, (0, 0), 1.5)
        f = w2 * 1.2                                                     # mesma lente da arma guia
        yy, xx = np.mgrid[0:h2, 0:w2].astype(np.float32)
        X, Y = (xx - w2 / 2) / f * Zs, (yy - h2 / 2) / f * Zs
        # normais da superfície (voltadas para a câmera)
        Tx = np.stack([np.gradient(X, axis=1), np.gradient(Y, axis=1), np.gradient(Zs, axis=1)], -1)
        Ty = np.stack([np.gradient(X, axis=0), np.gradient(Y, axis=0), np.gradient(Zs, axis=0)], -1)
        N = np.cross(Tx, Ty)
        N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9
        N *= np.where(N[..., 2:3] > 0, -1, 1)
        # posição da luz: superfície mais próxima em volta da boca (a própria arma), um pouco à frente
        mx, my = s.x * sc, s.y * sc
        r = max(3, int(w2 * 0.012))                               # tolera clique um pouco fora do cano
        x0, x1 = int(max(0, mx - r)), int(min(w2, mx + r + 1))
        y0, y1 = int(max(0, my - r)), int(min(h2, my + r + 1))
        Zm = float(Z[y0:y1, x0:x1].min()) if x1 > x0 and y1 > y0 else float(Z.min())
        gl3 = gl * sc / f * Zm                                           # comprimento da arma em unidades 3D
        Fz = np.array([F[0], F[1], F[2]], np.float32)
        Lp = np.array([(mx - w2 / 2) / f * Zm, (my - h2 / 2) / f * Zm, Zm], np.float32) + Fz * gl3 * 0.15
        Lp[2] = min(Lp[2], Zm - gl3 * 0.05)                              # nunca atrás da superfície da arma
        Lv = Lp - np.stack([X, Y, Zs], -1)
        dist = np.linalg.norm(Lv, axis=-1) + 1e-6
        lam = np.clip(((N * Lv).sum(-1) / dist + 0.2) / 1.2, 0, 1)      # Lambert com leve wrap
        # alcance medido pela distância arma-câmera (Zm): estável mesmo quando a escala do mapa perto da
        # câmera não bate com o tamanho da arma. Queda ~inverso do quadrado, com corte suave em q = 4.
        R3 = max(1e-6, P["light_size"] * 0.5 * Zm)
        q = dist / R3
        att = 1.0 / (1.0 + q * q) * np.clip((4.0 - q) / 1.5, 0, 1)
        m = lam * att * self._shooter_mask(Z, mx, my, Zm, w2)
        # sombra: caminha do pixel até a luz; se algo do mapa está na frente do raio, está ocluído
        sh_k = P.get("shadow", 0.8)
        if sh_k > 0:
            lx, ly = (Lp[0] / Lp[2]) * f + w2 / 2, (Lp[1] / Lp[2]) * f + h2 / 2
            occ = np.zeros_like(Z)
            bias = 0.04 * Zm * P.get("depth_range", 1.0)
            for t in np.linspace(0.06, 0.94, 22):
                sx = (xx + (lx - xx) * t).astype(np.float32)
                sy = (yy + (ly - yy) * t).astype(np.float32)
                zr = Zs + (Lp[2] - Zs) * t                                # profundidade do raio nesse ponto
                zs = cv2.remap(Z, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                occ = np.maximum(occ, smoothstep(bias, bias * 3, zr - zs))
            occ = cv2.GaussianBlur(occ, (0, 0), 1.2)
            m *= 1 - occ * sh_k
        m = m * min(1.0, k * P["light"]) * 1.4
        return cv2.resize(m.astype(np.float32), (self.W, self.H), interpolation=cv2.INTER_LINEAR)

    def _shooter_mask(self, Z, mx, my, Zm, w2):
        """Camada do atirador: pixels da frente da cena (até ~4x a distância da arma) LIGADOS à boca do cano
        (arma, mão, braço, rosto). O fundo, mesmo que perto na tela, fica de fora. Borda suave."""
        k = 4.0 * self.P.get("depth_range", 1.0)
        near = (Z < Zm * k).astype(np.uint8)
        n, lab = cv2.connectedComponents(near, connectivity=8)
        r = max(3, int(w2 * 0.02))
        x0, x1 = int(max(0, mx - r)), int(min(Z.shape[1], mx + r + 1))
        y0, y1 = int(max(0, my - r)), int(min(Z.shape[0], my + r + 1))
        ids = lab[y0:y1, x0:x1]
        ids = ids[ids > 0]
        if ids.size == 0:
            return np.ones_like(Z)
        keep = np.isin(lab, np.unique(ids)).astype(np.float32)
        # transição suave pela própria profundidade + leve desfoque na borda
        soft = np.clip((Zm * k * 1.25 - Z) / (Zm * k * 0.5), 0, 1)
        return cv2.GaussianBlur(keep * soft, (0, 0), 1.0)

    def _heat(self, heat, idx, s, age):
        P = self.P
        F, Up, a, l2, facing, gl = self.geom(s)
        S = 30 * P["scale"] * (s.sc / 3)
        amp = min(4.0, 1.0 + P["heat"] * 6) * (1 - (age - 1) / 4)
        sc = 4
        w, h = (self.W + sc - 1) // sc, (self.H + sc - 1) // sc
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) * sc
        dx, dy = xx - s.x, yy - s.y
        ca, sa = (F[0] / l2, F[1] / l2) if l2 > 1e-3 else (math.cos(a), math.sin(a))
        u, v = dx * ca + dy * sa, -dx * sa + dy * ca
        m = np.exp(-((u - S * 0.9) / (S * 1.6)) ** 2 - (v / (S * 1.2)) ** 2)
        fq = 7 / S
        seed = idx * 51 + 3
        ox = (fbm(u * fq - age * 0.7, v * fq, seed) - 0.5) * 2 * amp * m
        oy = (fbm(u * fq + 3.1, v * fq - age * 0.9, seed + 26) - 0.5) * 2 * amp * m
        ox = cv2.resize(ox.astype(np.float32), (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        oy = cv2.resize(oy.astype(np.float32), (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        return (ox, oy) if heat is None else (heat[0] + ox, heat[1] + oy)


def _birth(age, P):
    """No quadro do tiro a fumaça aparece mais, iluminada pelo flash; depois cai para a opacidade base."""
    w = P.get("smoke_warm", 0.85)
    return 1 + w * {0: 2.0, 1: 0.6}.get(age, 0.0)


def P_smoke(P):
    return P.get("smoke_size", 1.0)
