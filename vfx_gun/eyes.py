"""Olhos do atirador para o reflexo do flash (spec hit na córnea).

Usa o YuNet (detector de rosto do OpenCV Zoo, Apache 2.0) em `modelos/yunet/`, que devolve a posição dos dois
olhos. Cena escura: a imagem é clareada só para a detecção. Resultado guardado por quadro e tamanho.
"""
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).resolve().parent.parent / "modelos" / "yunet" / "face_detection_yunet_2023mar.onnx"
_det = {}
_cache = {}


def available():
    return MODEL.exists()


def find_eyes(rgb, key=None, min_conf=0.6):
    """rgb float 0..1 -> lista de (x, y, distância entre os olhos) de cada rosto achado."""
    if not MODEL.exists():
        return []
    h, w = rgb.shape[:2]
    ck = (key, w, h)
    if key is not None and ck in _cache:
        return _cache[ck]
    img = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)[..., ::-1]
    lum = float(img.mean())
    if lum < 70:                                          # cena escura: clareia só para detectar
        g = min(4.0, 90.0 / max(lum, 3.0))
        img = np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)
    d = _det.get((w, h))
    if d is None:
        d = cv2.FaceDetectorYN.create(str(MODEL), "", (w, h), min_conf, 0.3, 50)
        _det[(w, h)] = d
    _, faces = d.detect(img)
    out = []
    if faces is not None:
        for f in faces:
            r, l = (float(f[4]), float(f[5])), (float(f[6]), float(f[7]))
            dist = float(np.hypot(r[0] - l[0], r[1] - l[1]))
            out += [(r[0], r[1], dist), (l[0], l[1], dist)]
    if key is not None:
        if len(_cache) > 2000:
            _cache.clear()
        _cache[ck] = out
    return out
