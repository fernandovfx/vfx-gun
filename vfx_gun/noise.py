"""Ruído procedural vetorizado (value noise + fbm) com semente."""
import numpy as np

M32 = np.uint64(0xFFFFFFFF)


def _hash(xi, yi, s):
    h = (xi.astype(np.int64) * 374761393 + yi.astype(np.int64) * 668265263 + int(s) * 982451653) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return h.astype(np.float32) / 4294967296.0


def vnoise(x, y, s):
    xi, yi = np.floor(x), np.floor(y)
    xf, yf = x - xi, y - yi
    u, v = xf * xf * (3 - 2 * xf), yf * yf * (3 - 2 * yf)
    xi, yi = xi.astype(np.int64), yi.astype(np.int64)
    a, b = _hash(xi, yi, s), _hash(xi + 1, yi, s)
    c, d = _hash(xi, yi + 1, s), _hash(xi + 1, yi + 1, s)
    return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v


def fbm(x, y, s, octaves=4):
    t, a = np.zeros_like(x, dtype=np.float32), 0.5
    for i in range(octaves):
        t += a * vnoise(x, y, s + i * 17)
        x, y, a = x * 2.03, y * 2.03, a * 0.5
    return t / (1 - 0.5 ** octaves)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)
