"""Motor de mapa de profundidade (Depth Anything 3 via ONNX Runtime, roda na CPU).

* DepthEngine: carrega o modelo .onnx de `modelos/` e estima a profundidade de um quadro RGB.
* DepthCache: guarda um mapa por quadro em `<vídeo>_depth/d_00000.npy` (float16, 0 = perto, 1 = longe).
  Se o quadro pedido não tem mapa, devolve o do quadro calculado mais próximo (útil para still/plano fixo).
"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "modelos"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def find_model():
    for name in ("da3mono_large", "da3_base", "da3_small"):
        p = MODELS / name / f"{name}.onnx"
        if p.exists() and (p.with_suffix(".onnx.data").exists() or p.stat().st_size > 50e6):
            return p
    return None


class DepthEngine:
    def __init__(self, model_path=None, long_side=518):
        self.path = Path(model_path) if model_path else find_model()
        self.long_side = long_side
        self.sess = None
        self.device = "CPU"

    def available(self):
        if self.path is None:
            return False
        try:
            import onnxruntime  # noqa: F401
            return True
        except ImportError:
            return False

    def _load(self):
        if self.sess is None:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            # GPU quando houver: NVIDIA (CUDA/TensorRT, pacote onnxruntime-gpu) ou DirectML (onnxruntime-directml)
            pref = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
            avail = ort.get_available_providers()
            provs = [p for p in pref if p in avail] or ["CPUExecutionProvider"]
            try:
                self.sess = ort.InferenceSession(str(self.path), so, providers=provs)
            except Exception:
                self.sess = ort.InferenceSession(str(self.path), so, providers=["CPUExecutionProvider"])
            self.device = self.sess.get_providers()[0].replace("ExecutionProvider", "")
            inp = self.sess.get_inputs()[0]
            self.in_name, self.in_shape = inp.name, inp.shape
        return self.sess

    def _size(self, h, w):
        shp = self.in_shape
        if isinstance(shp[-1], int) and isinstance(shp[-2], int):       # modelo com tamanho fixo
            return shp[-2], shp[-1]
        k = self.long_side / max(h, w)
        return max(14, int(round(h * k / 14)) * 14), max(14, int(round(w * k / 14)) * 14)

    def infer(self, rgb):
        """rgb: HxWx3 float32 0..1 -> profundidade relativa HxW (0 perto, 1 longe), na resolução do modelo."""
        sess = self._load()
        h, w = rgb.shape[:2]
        th, tw = self._size(h, w)
        x = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
        if len(self.in_shape) == 5:                                     # DA3: (lote, vistas, 3, H, W)
            x = x[:, None]
        feed = {self.in_name: x}
        names = [i.name for i in sess.get_inputs()]
        if "extrinsics_in" in names:                                     # DA3 pede câmera (identidade basta)
            feed["extrinsics_in"] = np.eye(4, dtype=np.float32)[None, None]
        if "intrinsics_in" in names:
            K = np.array([[tw * 1.2, 0, tw / 2], [0, tw * 1.2, th / 2], [0, 0, 1]], np.float32)
            feed["intrinsics_in"] = K[None, None]
        outs = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feed)))
        d = np.squeeze(outs.get("depth", next(iter(outs.values())))).astype(np.float32)
        while d.ndim > 2:
            d = d[0]
        sky = outs.get("sky")
        if sky is not None and np.size(sky) == d.size:                   # céu = infinitamente longe
            sky = np.squeeze(sky).reshape(d.shape) > 0.5
            if 0 < sky.mean() < 0.9:
                d[sky] = np.percentile(d[~sky], 99.5)
        return normalize(d)


def normalize(d):
    """Profundidade relativa que preserva a proporção real (perspectiva): d / p99.5, em (0, 1].
    0 = colado na câmera, 1 = fundo. Mapas que vêm invertidos (disparidade) são corrigidos."""
    h, w = d.shape
    if d[int(h * 0.75):, int(w * 0.3):int(w * 0.7)].mean() > d[: int(h * 0.15)].mean():
        d = 1.0 / np.maximum(d, 1e-6)                                    # disparidade -> profundidade
    d = d - min(0.0, float(d.min()))
    return np.clip(d / max(np.percentile(d, 99.5), 1e-6), 1e-3, 1.0)


def preview(d):
    """Imagem cinza para ver o mapa (perto = claro), com mais contraste no que está perto."""
    return 1.0 - np.clip(d, 0, 1) ** 0.35


class DepthCache:
    def __init__(self, source_path):
        self.dir = Path(str(source_path)).with_suffix("")
        self.dir = self.dir.parent / f"{self.dir.name}_depth"
        self._mem = {}
        self._have = None

    def _file(self, i):
        return self.dir / f"d_{i:05d}.npy"

    def frames(self):
        if self._have is None:
            self._have = sorted(int(p.stem[2:]) for p in self.dir.glob("d_*.npy")) if self.dir.exists() else []
        return self._have

    def get(self, i):
        have = self.frames()
        if not have:
            return None
        j = min(have, key=lambda k: abs(k - i))
        if j not in self._mem:
            if len(self._mem) > 64:
                self._mem.clear()
            self._mem[j] = np.load(self._file(j)).astype(np.float32)
        return self._mem[j]

    def put(self, i, d):
        self.dir.mkdir(parents=True, exist_ok=True)
        np.save(self._file(i), d.astype(np.float16))
        self._mem[i] = d.astype(np.float32)
        self._have = None

    def generate(self, source, engine, frames, progress=None, cancel=None):
        for n, i in enumerate(frames):
            if cancel and cancel():
                break
            self.put(i, engine.infer(source.frame(i)))
            if progress:
                progress(n + 1, len(frames))
