"""Tracking da arma pelo plano.

Duas camadas:
  1. SAM 3.1 (Meta, prompt de texto: "pistol", "rifle"): máscara da arma em todos os quadros. Precisa de
     GPU NVIDIA + PyTorch + o pacote `sam3` e acesso aos pesos facebook/sam3.1 no Hugging Face. É opcional:
     sem ele o tracking roda só com a camada 2.
  2. Tracker de pontos (OpenCV): a partir dos pontos do encaixe (boca do cano, ferrolho, empunhadura...) num
     quadro-chave, acompanha a arma quadro a quadro para frente e para trás. Usa muitos pontos de textura
     DENTRO da arma (máscara do SAM, ou a região dos pontos sem SAM), estima o movimento com RANSAC
     (descarta o que escorregou para o fundo) e aplica esse movimento aos pontos do encaixe.
Com os pontos de cada quadro, a pose 3D sai do mesmo solver do encaixe por pontos (fit.solve_pose).
"""
import cv2
import numpy as np

SAM_PROMPTS = {"Pistola": "pistol", "Revólver": "revolver", "Fuzil": "rifle", "Fuzil AK": "rifle", "Submetralhadora": "submachine gun", "Escopeta": "shotgun"}


# ---- camada 1: SAM 3.1 ------------------------------------------------------------------------------
class SamTracker:
    def __init__(self):
        self.predictor = None
        self.error = None

    @staticmethod
    def available():
        try:
            import torch
            if not torch.cuda.is_available():
                return False, "sem GPU NVIDIA (CUDA)"
            import sam3  # noqa: F401
            return True, "SAM 3.1 pronto (GPU)"
        except ImportError as e:
            return False, f"falta instalar: {e.name}"

    def _load(self):
        if self.predictor is None:
            from sam3.model_builder import build_sam3_multiplex_video_predictor
            try:
                self.predictor = build_sam3_multiplex_video_predictor(use_fa3=True)
            except Exception:                                         # sem FlashAttention 3: caminho padrão
                self.predictor = build_sam3_multiplex_video_predictor(use_fa3=False)
        return self.predictor

    def masks(self, video_path, text, key_frame, anchor, progress=None, cancel=None):
        """Máscara (bool HxW) da arma por quadro. Entre os objetos achados pelo texto, fica o que contém
        (ou está mais perto de) `anchor` = boca do cano no quadro-chave."""
        import torch
        pred = self._load()
        sid = pred.handle_request({"type": "start_session", "resource_path": str(video_path)})["session_id"]
        try:
            pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": int(key_frame),
                                 "text": text})
            per_frame = {}
            for resp in pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid,
                                                    "propagation_direction": "both",
                                                    "start_frame_index": int(key_frame)}):
                if cancel and cancel():
                    break
                fi = resp.get("frame_index")
                out = resp.get("outputs") or {}
                ids, bm = out.get("out_obj_ids", []), out.get("out_binary_masks")
                if fi is None or bm is None:
                    continue
                if isinstance(ids, torch.Tensor):
                    ids = ids.cpu().numpy()
                if isinstance(bm, torch.Tensor):
                    bm = bm.cpu().numpy()
                per_frame[int(fi)] = {int(o): (bm[i][0] if bm[i].ndim == 3 else bm[i]).astype(bool)
                                      for i, o in enumerate(ids)}
                if progress:
                    progress(len(per_frame))
        finally:
            try:
                pred.handle_request({"type": "close_session", "session_id": sid})
            except Exception:
                pass
        # escolhe o objeto da arma pelo ponto da boca do cano no quadro-chave
        key = per_frame.get(int(key_frame), {})
        if not key:
            return {}
        ax, ay = int(anchor[0]), int(anchor[1])

        def dist(m):
            if 0 <= ay < m.shape[0] and 0 <= ax < m.shape[1] and m[ay, ax]:
                return 0.0
            ys, xs = np.nonzero(m)
            return float(np.min((xs - ax) ** 2 + (ys - ay) ** 2)) if xs.size else 1e18
        oid = min(key, key=lambda o: dist(key[o]))
        return {f: objs[oid] for f, objs in per_frame.items() if oid in objs}


# ---- camada 2: pontos ---------------------------------------------------------------------------------
LK = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def _gray(rgb):
    return cv2.cvtColor((np.clip(rgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)


def _region(points, mask, shape, pad):
    """Onde buscar textura da arma: a máscara do SAM (dilatada) ou a caixa dos pontos com folga."""
    if mask is not None and mask.any():
        m = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
        return m
    pts = np.array(points, np.float32)
    x0, y0 = np.maximum(pts.min(0) - pad, 0).astype(int)
    x1, y1 = np.minimum(pts.max(0) + pad, [shape[1] - 1, shape[0] - 1]).astype(int)
    m = np.zeros(shape, np.uint8)
    m[y0:y1 + 1, x0:x1 + 1] = 255
    return m


def _step(g0, g1, points, mask0):
    """Move os pontos do encaixe de g0 para g1 pelo movimento da textura da arma (afim + RANSAC)."""
    pad = max(12.0, 0.25 * float(np.ptp(np.array(points), axis=0).max()))
    region = _region(points, mask0, g0.shape, pad)
    feats = cv2.goodFeaturesToTrack(g0, maxCorners=300, qualityLevel=0.005, minDistance=3, mask=region)
    P = np.array(points, np.float32).reshape(-1, 1, 2)
    if feats is not None and len(feats) >= 6:
        f1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, feats, None, **LK)
        fb, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, f1, None, **LK)            # ida e volta
        ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((fb - feats).reshape(-1, 2), axis=1) < 1.0)
        if ok.sum() >= 6:
            A, inl = cv2.estimateAffine2D(feats[ok], f1[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0,
                                          maxIters=2000, confidence=0.995)
            if A is not None and inl is not None and inl.sum() >= 5:
                return cv2.transform(P, A).reshape(-1, 2), float(inl.mean())
    # pouca textura: segue os próprios pontos
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, P, None, **LK)
    if st is not None and st.all():
        return p1.reshape(-1, 2), 0.3
    return np.array(points, np.float32), 0.0


def track_points(source, key_frame, points, masks=None, progress=None, cancel=None, first=0, last=None):
    """Pontos do encaixe em todos os quadros [first, last]. Devolve {quadro: [(x, y), ...]} e a confiança
    por quadro (0..1; baixa = provável perda da arma, conferir)."""
    last = source.count - 1 if last is None else last
    out = {key_frame: [tuple(map(float, p)) for p in points]}
    conf = {key_frame: 1.0}
    total, done = last - first + 1, 1
    for direction in (1, -1):
        cur = np.array(points, np.float32)
        g_prev = _gray(source.frame(key_frame))
        n = key_frame + direction
        while first <= n <= last:
            if cancel and cancel():
                return out, conf
            g = _gray(source.frame(n))
            m0 = masks.get(n - direction) if masks else None
            cur, c = _step(g_prev, g, cur, m0)
            out[n] = [tuple(map(float, p)) for p in cur]
            conf[n] = c
            g_prev = g
            n += direction
            done += 1
            if progress:
                progress(done, total)
    return out, conf
