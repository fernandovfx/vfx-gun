"""Exportação: vídeo composto (MP4 H.264 ou MOV ProRes 422 HQ, com o áudio original) e passe isolado
(sequência PNG com canal alfa sobre fundo preto/transparente)."""
import subprocess
from pathlib import Path

import cv2
import numpy as np


class Source:
    """Quadros do vídeo de entrada (ou um fundo preto), como RGB float32 0..1."""

    def __init__(self, path=None, size=(1920, 1080), fps=24.0, frames=120):
        self.path = path
        if path:
            self.cap = cv2.VideoCapture(str(path))
            self.W = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.H = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 24.0
            self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        else:
            self.cap, (self.W, self.H), self.fps, self.count = None, size, fps, frames
        self._cache_i, self._cache = -1, None

    def frame(self, i):
        if self.cap is None:
            return np.zeros((self.H, self.W, 3), np.float32)
        if i != self._cache_i:
            if i != self._cache_i + 1:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, bgr = self.cap.read()
            if not ok:
                bgr = np.zeros((self.H, self.W, 3), np.uint8)
            self._cache_i, self._cache = i, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return self._cache


def export_composite(source, renderer, out_path, progress=None, cancel=None):
    """Vídeo final composto. .mp4 = H.264; .mov = ProRes 422 HQ. Mantém o áudio do original."""
    out_path = Path(out_path)
    W, H = source.W, source.H
    vcodec = (["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"] if out_path.suffix.lower() == ".mov"
              else ["-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p"])
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{W}x{H}",
           "-framerate", f"{source.fps:.6f}", "-i", "-"]
    if source.path:
        cmd += ["-i", str(source.path), "-map", "0:v", "-map", "1:a?", "-c:a", "aac" if out_path.suffix.lower() == ".mp4" else "copy",
                "-shortest"]
    enc = subprocess.Popen(cmd + vcodec + [str(out_path)], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for i in range(source.count):
            if cancel and cancel():
                break
            img = renderer.composite(source.frame(i), i)
            enc.stdin.write((np.clip(img, 0, 1) * 65535 + 0.5).astype("<u2").tobytes())
            if progress:
                progress(i + 1, source.count)
    finally:
        enc.stdin.close()
        err = enc.stderr.read().decode(errors="replace")
        if enc.wait() != 0:
            raise RuntimeError(err[-800:])
    return out_path


def export_alpha_pass(source, renderer, out_dir, progress=None, cancel=None):
    """Só o efeito (flash + faíscas + fumaça) com alfa: PNG RGBA por quadro (16 bits)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(source.count):
        if cancel and cancel():
            break
        rgba, _, _ = renderer.frame_layers(i)
        a = rgba[..., 3:4]
        rgb = np.where(a > 1e-4, rgba[..., :3] / np.maximum(a, 1e-4), 0)            # despré-multiplica
        out = np.dstack([np.clip(rgb, 0, 1), np.clip(a, 0, 1)])
        bgra = (out[..., [2, 1, 0, 3]] * 65535 + 0.5).astype(np.uint16)
        cv2.imwrite(str(out_dir / f"vfx_{i:05d}.png"), bgra)
        if progress:
            progress(i + 1, source.count)
    return out_dir
