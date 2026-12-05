"""Baixa os modelos de IA que o VFX Gun usa (não ficam no GitHub por tamanho e licença).

    python baixar_modelos.py                  # profundidade DA3 Base (Apache 2.0, uso comercial ok)
    python baixar_modelos.py --depth mono_large   # DA3 Mono Large (melhor, CC BY-NC 4.0: só uso não comercial)
    python baixar_modelos.py --sam            # SAM 3.1 para o tracking (GPU NVIDIA; precisa de acesso aprovado
                                              # em huggingface.co/facebook/sam3.1 e `hf auth login` antes)
"""
import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEPTH_REPO = "https://huggingface.co/SpatialHub/depth-anything-3-onnx/resolve/main/"
DEPTH = {"base": "da3_base", "small": "da3_small", "mono_large": "da3mono_large"}


def fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  já existe: {dest.name}")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")

    def hook(n, bs, total):
        if total > 0:
            sys.stdout.write(f"\r  {dest.name}: {min(100, n * bs * 100 // total)}%")
            sys.stdout.flush()
    urllib.request.urlretrieve(url, tmp, hook)
    tmp.replace(dest)
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", choices=list(DEPTH), default="base")
    ap.add_argument("--sam", action="store_true", help="baixar também o SAM 3.1 (tracking)")
    a = ap.parse_args()
    name = DEPTH[a.depth]
    print(f"Profundidade: {name}")
    for f in (f"{name}.onnx", f"{name}.onnx.data"):
        fetch(DEPTH_REPO + f, ROOT / "modelos" / name / f)
    print("Detector de rosto YuNet (reflexo do flash nos olhos, Apache 2.0):")
    fetch("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
          ROOT / "modelos" / "yunet" / "face_detection_yunet_2023mar.onnx")
    if a.sam:
        print("SAM 3.1 (Meta):")
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            sys.exit("  instale o huggingface_hub (pip install huggingface_hub) e o pacote sam3 primeiro.")
        try:
            from sam3.model_builder import download_ckpt_from_hf
            print("  ", download_ckpt_from_hf(version="sam3.1"))
        except ImportError:
            sys.exit("  instale o pacote oficial: git clone https://github.com/facebookresearch/sam3 && pip install -e sam3")
        except Exception as e:  # noqa: BLE001
            sys.exit(f"  falhou: {e}\n  Peça acesso em https://huggingface.co/facebook/sam3.1 e rode `hf auth login`.")
    print("Pronto.")


if __name__ == "__main__":
    main()
