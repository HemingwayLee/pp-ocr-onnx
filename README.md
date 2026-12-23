# pp-ocr-onnx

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

![Pipeline: offline conversion with paddle2onnx, then run-time inference where only det.onnx and rec.onnx run inside onnxruntime](docs/images/onnx-pipeline.svg)

`backend/onnx_ocr_service.py` then runs these files with `onnxruntime`, so the
inference path doesn't need PaddlePaddle.

An ONNX file contains only the neural network. The pipeline steps around it
are not part of the model, so the service implements them itself in NumPy and
OpenCV:

- Image resizing and normalization (pre-processing)
- DB post-processing: thresholding the probability map, finding box contours
  and unclipping them
- Cropping each text region
- CTC decoding of the recognition output into characters, using the character
  dictionary

The character dictionary is currently read from the installed `paddleocr`
package. That is the one remaining Paddle-side dependency of the ONNX path.
