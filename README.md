# VFX Gun — Muzzle Flash & Ballistic VFX Compositor

App desktop (Python + PySide6) para adicionar disparos realistas a um vídeo: abre um `.mov`/`.mp4`,
você encaixa uma arma 3D guia na arma da cena e exporta o vídeo pronto, sem máscara.

## O que faz

- **Arma 3D guia** (Pistola, Revólver, Fuzil, Fuzil AK, Submetralhadora e Escopeta; não renderiza): posição, giro 3D e escala com o mouse, ou
  **encaixe por pontos** (tecla P): clique a boca do cano e mais 3 pontos visíveis e a pose 3D é calculada.
- **Tracking da arma** (tecla T): a partir do encaixe, acompanha a arma pelo plano e recalcula a pose em cada
  quadro. Com GPU NVIDIA usa o **SAM 3.1** (prompt de texto: `pistol`, `rifle`) para recortar a arma.
- **Predefinições por arma** (calibração própria): pistola 9 mm, .40/.45, .50, com silenciador; fuzil AK-47,
  AR-15/M4 (quebra-chamas, 5 pétalas), 7,62 de batalha (6 pétalas), submetralhadora, revólver e escopeta 12
  (faíscas em trilha curva). Combinam com Dia/Noite.
- **Flash configurável**: perfil da pluma (cabeça, sino, retângulo, serrilhado, duas corcovas, meia-lua ou **curva livre**
  desenhada no editor), comprimento, **diâmetro**, turbulência (intensidade e detalhe), **cor base** ou temperatura,
  queda de brilho, energia → cor, **idade do flash** e **pétalas** (1 a 8 em estrela, ou arranjos para cima, para os lados, em T, em + e em X; diâmetro, perfil e raio do cano).
- **Variação por tiro**: brilho, forma e idade aleatórios, para nenhum disparo de uma rajada sair igual.
- **Rajada (tecla R)**: cadência (tiros/s) e número de cartuchos; cria os disparos com a pose do tracking.
- **Máscara automática pela profundidade**: o que está na frente da arma tapa o flash, sem rotoscopia.
- **Reflexo do flash nos olhos**: o rosto e os olhos do atirador são achados sozinhos (YuNet) e ganham o brilho do
  disparo na córnea, do lado da arma, só no quadro do tiro.
- **Câmera**: obturador global ou **rolante (CMOS)** — o flash e a luz acendem só numa faixa do quadro, como em
  câmera digital; ângulo do obturador, tempo de leitura e posição da faixa.
- **Saída**: highlight rolloff e composição em luz linear (opcional).
- **Ciclo do disparo** por clique: flash no quadro *t*, resíduo em *t+1*, fagulhas com motion blur,
  fumaça persistente (arrasto, expansão, subida térmica, dissipação) e deslocamento de ar.
- **Fumaça real**: importa elementos filmados com alfa (PNG/MP4/MOV) e escolhe pelo ângulo da arma
  (frente / diagonal / lado); sem elemento, usa fumaça procedural.
- **Ambientes**: predefinições *Dia (ambiente claro)* e *Noite / interno* para pistola com pólvora sem fumaça.
- **Profundidade (Depth Anything 3)**: luz do disparo em 3D sobre a cena — difusa pelas normais,
  queda com a distância real e sombra por oclusão na arma, mão e rosto.
- **Exportação**: MP4 H.264 ou MOV ProRes 422 HQ (com o áudio original) e passe isolado PNG 16 bits com alfa.

## Instalação

Requer Python 3.10+ e [ffmpeg](https://ffmpeg.org/) no PATH.

```
pip install -r requirements.txt
python app.py            # ou run_vfxgun.bat
python app.py video.mov  # abre direto com um vídeo
```

### Modelo de profundidade (opcional)

Rode `python baixar_modelos.py` (DA3 Base, uso comercial ok) ou `python baixar_modelos.py --depth mono_large`.
Se preferir baixar à mão: um export ONNX do Depth Anything 3 em `modelos/<nome>/<nome>.onnx`
(com o `.onnx.data` ao lado). O app procura, nesta ordem: `da3mono_large`, `da3_base`, `da3_small`.
Exports prontos: [SpatialHub/depth-anything-3-onnx](https://huggingface.co/SpatialHub/depth-anything-3-onnx).

Licenças dos pesos: DA3 Small/Base = Apache 2.0; DA3 Mono Large/Large/Giant = CC BY-NC 4.0 (uso não comercial).
Os pesos não fazem parte deste repositório.

### GPU (recomendado para produção)

- Profundidade na GPU: troque `onnxruntime` por `onnxruntime-gpu` (NVIDIA) ou `onnxruntime-directml`.
- SAM 3.1 para o tracking (NVIDIA, CUDA 12.6+): instale PyTorch com CUDA e o pacote oficial
  [facebookresearch/sam3](https://github.com/facebookresearch/sam3) (`pip install -e .`), peça acesso aos pesos em
  [facebook/sam3.1](https://huggingface.co/facebook/sam3.1), faça `hf auth login` e rode `python baixar_modelos.py --sam`. O app detecta sozinho;
  sem ele, o tracking usa só os pontos (CPU).

### Elementos de fumaça

Use **Importar elemento…** no painel. Os elementos ficam em `elementos/<nome>/` (PNG + `meta.json`)
e não são distribuídos aqui; use material com licença para o seu trabalho.

## Uso rápido

| Mouse / tecla | Ação |
|---|---|
| Esquerdo fora da arma ou no ponto da boca | posição (cria o disparo no quadro atual) |
| Esquerdo arrastando sobre a arma | gira em 3D (trackball) |
| Direito arrastando | gira no eixo da câmera |
| Roda | escala da arma |
| P | encaixe por pontos |
| T | rastrear a arma pelo plano |
| R | criar rajada a partir do quadro atual |
| Direito sem arrastar / Delete | apaga o disparo |
| ← → / Espaço | quadro a quadro / play |

## Estrutura

```
app.py                 interface PySide6
vfx_gun/model.py       parâmetros, ambientes, disparos, arma 3D
vfx_gun/renderer.py    flash, fagulhas, fumaça, luz 3D, calor
vfx_gun/depth.py       Depth Anything 3 (ONNX Runtime, GPU quando houver) + cache de mapas
vfx_gun/fit.py         encaixe da arma por pontos (solver de pose)
vfx_gun/track.py       tracking: SAM 3.1 (máscara) + pontos (OpenCV)
vfx_gun/elements.py    biblioteca e importação de fumaça real
vfx_gun/exporter.py    leitura do vídeo e exportação via ffmpeg
```

## Licença

MIT — veja [LICENSE](LICENSE).
