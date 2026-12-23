# pp-ocr-onnx

Japanese OCR with the PP-OCR models, running on two interchangeable engines.
The backend needs neither PaddlePaddle nor the `paddleocr` package.

| Engine | Endpoints | Models | Code |
|---|---|---|---|
| TensorFlow | `/api/ocr`, `/api/segm`, `/api/segm-ocr` | `tf_models/` | `backend/tf_ocr_service.py` |
| ONNX Runtime | `/api/onnx/segm`, `/api/onnx/segm-ocr` | `onnx_models/` | `backend/onnx_ocr_service.py` |

`/api/engines` lists the available engines and their language. The `segm`
endpoints also return a JPEG with the boxes drawn on it; add `?annotate=false`
to skip it.

Both engines share `backend/pipeline.py`, which does everything around the
networks. Start the full stack with:

```bash
docker compose -f docker-compose.dev.yml up --build
```

## PP-OCR models

[PP-OCR](https://github.com/PaddlePaddle/PaddleOCR) is the OCR model family
from PaddleOCR. It isn't a single model, but a pipeline of up to three small
ones:

| Stage | What it does | Source model in this project |
|---|---|---|
| Detection (`det`) | Finds text regions in the image, using the DB (Differentiable Binarization) algorithm | `Multilingual_PP-OCRv3_det_infer` |
| Angle classification (`cls`) | Detects text lines that are upside down (0° or 180°) | `ch_ppocr_mobile_v2.0_cls_infer` |
| Recognition (`rec`) | Reads the characters in each cropped text line, decoded with CTC | `japan_PP-OCRv4_rec_infer` |

Recognition models are specific to a language or script. The detection model
here is multilingual, and the angle classifier is shared by all languages. That
is why the three models come from different PP-OCR versions.

### Where the models are stored

All model files are stored in this repository, in three folders:

```
pp-ocr-onnx/
├── tf_models/japan/                               # TensorFlow SavedModels
│   ├── det/                                       # 4.8 MB
│   ├── rec/                                       # 19 MB
│   └── cls/                                       # 1.2 MB
├── onnx_models/japan/                             # ONNX models
│   ├── det.onnx                                   # 2.3 MB
│   ├── rec.onnx                                   # 9.3 MB
│   └── cls.onnx                                   # 569 KB
└── paddleocr_models/whl/                          # original Paddle models
    ├── det/ml/Multilingual_PP-OCRv3_det_infer/
    ├── rec/japan/japan_PP-OCRv4_rec_infer/
    └── cls/ch_ppocr_mobile_v2.0_cls_infer/
```

The Paddle models are only the source for conversion; the backend doesn't read
them. Each of their folders contains:

| File | Contents |
|---|---|
| `inference.pdmodel` | Network graph |
| `inference.pdiparams` | Weights |
| `inference.pdiparams.info` | Extra parameter metadata, not needed for conversion |

### PaddleOCR's default download folders

Outside this project, PaddleOCR downloads models to a cache in your home folder:

| PaddleOCR version | Cache folder |
|---|---|
| 2.x | `~/.paddleocr/` |
| 3.x | `~/.paddlex/official_models/` |

`paddleocr_models/` has the same layout as the 2.x cache. This project doesn't
use either cache at run time.

To convert the models again or add a language, see
[scripts/README.md](scripts/README.md).

## About the ONNX format

[ONNX](https://onnx.ai) (Open Neural Network Exchange) is an open,
framework-neutral file format for trained neural networks. Each `.onnx` file
holds the whole model:

- **The computation graph**: a list of nodes such as `Conv`, `Relu` and
  `MatMul`, wired together by named tensors. Every node is an operator from a
  standard, versioned operator set (the *opset*). This project exports with
  opset 11 (see `scripts/convert_to_onnx.py`).
- **The weights**: stored inside the same file, usually as initializer
  tensors. The files in this project were written by `paddle2onnx`, which
  stores them as `Constant` nodes in the graph instead.
- **Input/output signatures**: names, data types and shapes. A dimension can
  be dynamic (a name such as `N` or `W`, any size accepted) or fixed (a number
  the runtime enforces).

![Inside an .onnx file: ModelProto with metadata, and a GraphProto holding inputs, operator nodes, weights and outputs](docs/images/onnx-anatomy.svg)

The diagram uses the real values from `onnx_models/japan/rec.onnx`. Fixed
dimensions matter in practice: onnxruntime rejects a `rec.onnx` input whose
height isn't 48. `det.onnx` was exported with a fixed 960 × 960 input, so it
only accepts that size. To check a model's signature yourself, open it in
[Netron](https://netron.app) or run:

```python
import onnx
m = onnx.load("onnx_models/japan/rec.onnx")
print(m.opset_import, m.graph.input, m.graph.output)
```

The file is a Protocol Buffers message. Because the operators are part of an
open spec and don't depend on a framework, many runtimes can execute the
model: ONNX Runtime, TensorRT, OpenVINO, Core ML (through converters),
onnxruntime-web, and others. None of them need the framework that trained the
model.

### How it compares to other formats

![File layout of ONNX, PyTorch, TensorFlow SavedModel and PaddlePaddle inference models](docs/images/format-comparison.svg)

| | ONNX (`.onnx`) | PyTorch (`.pt` / `.pth`) | TensorFlow (SavedModel / `.h5` / `.keras` / `.tflite`) | PaddlePaddle inference model (used by PP-OCR) |
|---|---|---|---|---|
| **What's in the file** | Graph and weights in one file | Usually just a pickled `state_dict` (weights only). TorchScript `.pt` also holds the graph | SavedModel is a folder (`saved_model.pb` graph + `variables/` weights). `.h5`/`.keras` hold Keras layers and weights | Two files: `inference.pdmodel` (graph, protobuf) and `inference.pdiparams` (weights). Paddle 3.x uses `inference.json` in place of `.pdmodel` |
| **Needs model source code to load?** | No | Yes for a `state_dict` (you must instantiate the Python class). No for TorchScript | No for SavedModel. Custom Keras layers need their code | No |
| **Runtime required** | Any ONNX-compatible runtime (e.g. `onnxruntime`, ~tens of MB) | PyTorch / LibTorch | TensorFlow, or TF Lite for `.tflite` | PaddlePaddle or Paddle Inference (hundreds of MB) |
| **Main purpose** | Exchange and deployment across frameworks and hardware | Training checkpoints and research | Training and serving inside the TF ecosystem, plus mobile/edge with TFLite | Training and serving inside the Paddle ecosystem |
| **Safe to load untrusted files?** | Yes (plain protobuf, no code execution) | No for pickled files: loading can run arbitrary code (use `weights_only=True`) | Generally yes | Generally yes |
| **Trainable after export?** | Inference-oriented. Training is possible but rare | Yes | Yes (SavedModel/Keras) | No (inference models are frozen) |

In short, `.pt` and Keras files belong to their training frameworks. A Paddle
inference model and a TF SavedModel are frozen graphs, but only their own
runtimes can run them. ONNX is a frozen graph that any compatible runtime can
run.

### How this project uses ONNX

PP-OCR ships its detection, recognition and angle-classification models in the
Paddle inference format (see `paddleocr_models/`).
`scripts/convert_to_onnx.py` converts them to ONNX with `paddle2onnx` and
writes the results to `onnx_models/<lang>/{det,cls,rec}.onnx`:

![Pipeline: offline conversion with paddle2onnx, then run-time inference where det.onnx, cls.onnx and rec.onnx run inside onnxruntime](docs/images/onnx-pipeline.svg)

`backend/onnx_ocr_service.py` then runs these files with `onnxruntime`.
`scripts/convert_to_tf.py` also converts them to the TensorFlow SavedModels
that `backend/tf_ocr_service.py` runs.

The model files contain only the neural networks. The steps around them are
implemented in `backend/pipeline.py` with NumPy and OpenCV:

- Resizing, padding and normalizing the image (pre-processing)
- DB post-processing: thresholding the probability map, finding box contours
  and unclipping them
- Cropping each text line, and turning it if it is vertical or upside down
- CTC decoding of the recognition output into characters, using the character
  dictionary

The dictionary, `backend/dicts/japan_dict.txt`, is copied from PaddleOCR 2.7.3
(Apache License 2.0). Its line order must match the recognition model's output
classes, so don't edit it.
