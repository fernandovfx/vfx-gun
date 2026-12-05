"""Biblioteca de fumaça REAL: elementos filmados com alfa em elementos/<nome>/ (PNGs + meta.json).

Cada elemento tem um ângulo (front, angled, side). Importa .mov com alfa (ex.: ActionVFX ProRes 4444)
ou prévia em fundo preto (recorte por luminosidade + garbage matte em volta da nuvem). Elementos gravados
em câmera lenta são convertidos para tempo real pela fps de gravação.
"""
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
LIB = ROOT / "elementos"


class Element:
    def __init__(self, name, meta, frames):
        self.name, self.meta, self.frames = name, meta, frames      # frames: lista de RGBA float32 pré-multiplicado

    @property
    def angle(self):
        return self.meta.get("angle", "side")


class LazyFrames:
    """Quadros do elemento lidos do disco sob demanda (cache dos últimos usados). Um elemento longo (ex.: 15 s
    gerado por IA, 362 quadros) não cabe inteiro na memória como float32."""

    def __init__(self, files, cache=48):
        self.files, self.cache, self._mem = files, cache, {}

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        a = self._mem.get(f)
        if a is None:
            a = np.asarray(Image.open(f).convert("RGBA"), dtype=np.float32) / 255.0
            a[..., :3] *= a[..., 3:4]                         # pré-multiplica
            if len(self._mem) >= self.cache:
                self._mem.pop(next(iter(self._mem)))
            self._mem[f] = a
        return a


def load_library():
    out = {}
    if not LIB.exists():
        return out
    for d in sorted(LIB.iterdir()):
        mf = d / "meta.json"
        if not mf.exists():
            continue
        meta = json.loads(mf.read_text(encoding="utf8"))
        first = meta.get("first_smoke", 0)
        files = [d / f"{i:03d}.png" for i in range(first, meta["frames"])]
        files = [f for f in files if f.exists()]
        frames = LazyFrames(files) if files else None
        if frames:
            out[d.name] = Element(d.name, meta, frames)
    return out


def pick(library, facing, mode="auto"):
    """Escolhe o elemento: manual ('el:nome'), ou pelo quanto o cano aponta para a câmera (|F.z|)."""
    if mode == "procedural" or not library:
        return None
    if mode.startswith("el:"):
        return library.get(mode[3:])
    want = "front" if facing > 0.97 else "angled" if facing > 0.4 else "side"
    hit = [e for e in library.values() if e.angle == want]
    if hit:
        return hit[0]
    # sem o ângulo exato: só aceita um elemento de frente para a diagonal (testado: o de lado deformado não serve)
    if want == "angled":
        return next((e for e in library.values() if e.angle == "front"), None)
    return None


# ---- importação ------------------------------------------------------------------------------------
def _box(a, r, axis):
    c = np.cumsum(np.pad(a, [(r + 1, r) if i == axis else (0, 0) for i in range(a.ndim)], mode="edge"), axis=axis)
    return (np.take(c, np.arange(2 * r + 1, c.shape[axis]), axis=axis)
            - np.take(c, np.arange(0, c.shape[axis] - 2 * r - 1), axis=axis)) / (2 * r + 1)


def blur(a, r):
    for _ in range(3):
        a = _box(_box(a, r, 0), r, 1)
    return a


def _fps(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate,pix_fmt",
                        "-of", "json", str(path)], capture_output=True, text=True, check=True)
    s = json.loads(r.stdout)["streams"][0]
    n, d = s["r_frame_rate"].split("/")
    return float(n) / float(d), s.get("pix_fmt", "")


def import_element(src, name, angle, rec_fps=0.0):
    """Converte um vídeo de fumaça em elemento (24 qd/s em tempo real, máx. 960 px)."""
    d = LIB / name
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*"):
        f.unlink()
    file_fps, pix = _fps(src)
    speed = (file_fps / rec_fps) if rec_fps > 0 else 1.0
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src),
                    "-vf", f"setpts=PTS*{speed:.6f},fps=24,scale='min(960,iw)':-2", "-pix_fmt", "rgba",
                    str(d / "f%04d.png")], check=True, capture_output=True)
    files = sorted(d.glob("f*.png"))
    for i, f in enumerate(files):
        f.rename(d / f"{i:03d}.png")
    files = sorted(d.glob("[0-9][0-9][0-9].png"))
    if not files:
        raise RuntimeError("nenhum quadro extraído")
    has_alpha = any(k in pix for k in ("yuva", "rgba", "argb", "bgra", "abgr", "gbrap", "ya"))
    if not has_alpha:
        lw = np.array([0.3, 0.59, 0.11], np.float32)
        acc = None
        for f in files:
            l = np.asarray(Image.open(f).convert("L"), dtype=np.float32) / 255
            acc = l if acc is None else np.maximum(acc, l)
        big = blur((acc > 0.35).astype(np.float32), 30)
        cy, cx = np.unravel_index(np.argmax(big), big.shape)
        hh, ww = acc.shape
        yy, xx = np.mgrid[0:hh, 0:ww]
        matte = np.clip((0.42 * hh - np.hypot(xx - cx, yy - cy)) / (0.12 * hh), 0, 1).astype(np.float32)
        for f in files:
            rgb = np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 255
            a = np.clip((rgb @ lw - 0.04) / 0.6, 0, 1) * matte
            c = np.clip(rgb / np.maximum(a, 0.05)[..., None], 0, 1)
            c = c * 0.5 + (c @ lw)[..., None] * 0.5
            Image.fromarray((np.dstack([c, a]) * 255 + 0.5).astype(np.uint8), "RGBA").save(f)
    anchor, first = None, 0
    for i, f in enumerate(files):
        a = np.asarray(Image.open(f))[..., 3].astype(float)
        if a.sum() > a.size * 0.002:
            ys, xs = np.nonzero(a > 40)
            if xs.size:
                anchor, first = [float(np.median(xs)), float(np.median(ys))], i
                break
    w, h = Image.open(files[0]).size
    meta = {"frames": len(files), "anchor": anchor or [w / 2, h / 2], "first_smoke": first, "angle": angle,
            "real_time": True, "rec_fps": rec_fps or file_fps, "gun_len_px": w * 0.45, "size": [w, h]}
    (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf8")
    return meta
